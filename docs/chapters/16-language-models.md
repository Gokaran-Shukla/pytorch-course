# Chapter 16 — Language modelling

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. State the autoregressive factorization of a sequence distribution and connect cross-entropy loss, perplexity, bits per character and bits per byte.
    2. Build character-level and byte-level BPE tokenizers from scratch, train BPE merges, and explain why tokenization changes what a "loss value" means.
    3. Prepare next-token datasets correctly (shifted targets, windows, document separators, padding masks with `ignore_index`).
    4. Implement a GPT-style decoder-only transformer from scratch in PyTorch: causal self-attention, pre-norm blocks, weight tying, GPT-2 initialization, and count its parameters analytically.
    5. Train it with AdamW parameter groups, warmup plus cosine decay, gradient clipping and honest validation, and compare the loss to the true entropy floor of the data.
    6. Implement greedy, temperature, top-k, top-p (nucleus), min-p and repetition-penalty decoding, and reason about their effect on the next-token distribution.
    7. Implement a key-value (KV) cache, prove it gives the same logits as a full forward pass, and compute its memory cost (including multi-query and grouped-query attention).
    8. Make back-of-the-envelope scaling estimates: parameters, training FLOPs ($6ND$), compute-optimal token budgets and training memory.

**Prerequisites:** [Chapter 8](08-losses-optimizers.md) (cross-entropy, AdamW, schedulers), [Chapter 9](09-data-pipelines.md) (datasets), [Chapter 10](10-training-loop.md) (training loops), and especially [Chapter 15](15-attention-transformers.md) (attention, masks, positional encodings, transformer blocks). This chapter assumes you can already write multi-head attention; here we assemble it into a complete language model and focus on everything around it: tokens, data, training, decoding and inference efficiency.

---

## 16.1 The language modelling problem

A **language model** (LM) is a probability distribution over sequences of discrete symbols (tokens) $x_{1:T}=(x_1,\dots,x_T)$ drawn from a vocabulary $\mathcal{V}$ of size $V$. Every joint distribution can be written exactly with the chain rule of probability:

$$
p(x_{1:T}) = \prod_{t=1}^{T} p(x_t \mid x_{<t}).
$$

This is not an approximation, it is an identity. An **autoregressive** language model parameterizes each conditional $p_\theta(x_t\mid x_{<t})$ with a neural network that outputs a vector of $V$ logits $\mathbf z_t$, turned into probabilities by a softmax. Because each factor is a normalized categorical distribution, the product is automatically normalized: autoregressive models give **exact, tractable likelihoods**, which is why they are also used outside text (spin configurations, molecules, protein sequences, audio codes).

**Training objective.** Maximum likelihood on a corpus means minimizing the average negative log-likelihood (NLL) per token,

$$
\mathcal L(\theta) = -\frac{1}{N}\sum_{n=1}^{N} \log p_\theta(x_n \mid x_{<n}),
$$

which is exactly `F.cross_entropy(logits, targets)` averaged over all positions. If the data come from a true distribution $p$, the expected loss decomposes as

$$
\mathbb E_p[-\log p_\theta] = \underbrace{H(p)}_{\text{irreducible entropy}} + \underbrace{D_{\mathrm{KL}}(p\,\|\,p_\theta)}_{\ge 0},
$$

so the loss can never go below the **entropy rate** of the source. This is the "irreducible loss" that appears in every scaling law. On real text we do not know $H(p)$; in this chapter we will train on a synthetic corpus whose entropy we *can* compute exactly, so you will see how close a small GPT gets to the floor.

**Units and derived metrics.**

| Quantity | Definition | Notes |
|---|---|---|
| NLL / cross-entropy (nats) | $\mathcal L$ with natural log | what PyTorch returns |
| bits per token | $\mathcal L/\ln 2$ | |
| perplexity (PPL) | $e^{\mathcal L}$ | "effective number of equally likely choices" |
| bits per character (BPC) | total bits / number of characters | tokenizer-independent for a fixed text encoding |
| bits per byte (BPB) | total bits / number of UTF-8 bytes | the fairest cross-tokenizer comparison |

A model that knows nothing assigns $1/V$ to every token, so its loss is $\ln V$ and its perplexity is $V$. **A freshly initialized LM should start near $\ln V$**; if it starts far above, the initialization is wrong (we will see a dramatic example in 16.6).

The simplest LMs are **$n$-gram count models**: estimate $p(x_t\mid x_{t-n+1:t-1})$ by counting. Let us build the corpus we will use all chapter and measure count-based unigram and bigram models against the exact entropy floor. The corpus generator is a tiny probabilistic grammar: each sentence is a subject, a verb, an object and, with probability one half, an adverbial phrase. Because we wrote the grammar, the entropy per sentence is known exactly: $3+3+3$ bits for the three uniform choices among 8 words each, plus $H(\text{adverb}) = 1 + \tfrac12\log_2 6$ bits for "no adverb vs one of six".

```python
import math, random
import torch

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

text = make_corpus()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(ids))
train, val = ids[:n], ids[n:]
print(f"characters: {len(text)}, vocabulary size V = {V}")

# exact entropy rate of the source, in nats per character
H_sentence = (3 + 3 + 3 + 1 + 0.5 * math.log2(6)) * math.log(2)
mean_len = len(text) / text.count("\n")          # characters per sentence incl. newline
print(f"entropy floor: {H_sentence / mean_len:.4f} nats/char")

def nll(logp, x_prev, x_next):
    return -logp[x_prev, x_next].mean().item()

# uniform model
print(f"uniform:  {math.log(V):.4f} nats/char  (ppl {V})")
# unigram with add-one smoothing
uni = torch.bincount(train, minlength=V).float() + 1
logp_uni = (uni / uni.sum()).log()
l_uni = -logp_uni[val].mean().item()
print(f"unigram:  {l_uni:.4f} nats/char  (ppl {math.exp(l_uni):.2f})")
# bigram with add-alpha smoothing
for alpha in [1.0, 0.01]:
    counts = torch.zeros(V, V)
    counts.index_put_((train[:-1], train[1:]), torch.ones(n - 1), accumulate=True)
    probs = (counts + alpha) / (counts + alpha).sum(1, keepdim=True)
    l_bi = nll(probs.log(), val[:-1], val[1:])
    print(f"bigram (alpha={alpha}): {l_bi:.4f} nats/char  (ppl {math.exp(l_bi):.2f}, "
          f"{l_bi / math.log(2):.3f} bits/char)")
```

**What you should see.** The corpus has 78,965 characters and $V=26$ distinct symbols (lowercase letters that occur, space, period and newline). The exact entropy floor is **0.1982 nats/char**. The uniform model sits at $\ln 26 = 3.2581$ (perplexity 26), the unigram model at 2.9389 (perplexity 18.89), and the bigram model at 1.9074 with $\alpha=1$ and 1.9006 with $\alpha=0.01$ (perplexity about 6.7, or 2.74–2.75 bits per character).

Three lessons hide in these numbers. First, every bit of structure the model captures lowers the loss: uniform → unigram → bigram. Second, the bigram model is still far above the entropy floor, because predicting "the electron *moves*" requires remembering several characters back; a bigram cannot. Closing that gap is exactly what context length and attention buy. Third, smoothing matters: `index_put_(..., accumulate=True)` builds the count matrix in one vectorized call (the same scatter-add idea we will use for graph neural networks in [Chapter 17](17-graph-neural-networks.md)), and the pseudo-count $\alpha$ trades bias for variance on rare transitions.

!!! warning "Perplexities are only comparable for the same tokenization"
    A word-level model with perplexity 80 and a character-level model with perplexity 3 cannot be ranked by those numbers: one is per word, the other per character. Convert both to **total bits divided by a fixed unit of text** (characters or, better, UTF-8 bytes). Section 16.12 works an example.

!!! note "Why the log of a product"
    We always sum log-probabilities instead of multiplying probabilities: the probability of a 1,000-character text under a good model is around $e^{-200}$, far below the smallest positive `float32` (about $10^{-45}$ for subnormals). The log turns a hopeless underflow into a well-behaved sum.

---

## 16.2 Character-level tokenization

A **tokenizer** maps text to a sequence of integer ids and back. The simplest one uses characters: the vocabulary is the set of characters in the training text, `encode` looks each up, `decode` joins them. Three practical questions arise immediately.

1. **Unknown symbols.** A character absent from training (say "é") has no id. Options: map it to a reserved `<unk>` id (information is lost and decoding is no longer the inverse), or work at the byte level so that every string is representable (16.3).
2. **Special tokens.** Models often need `<bos>` (beginning of sequence), `<eos>` (end of sequence, lets the model learn when to stop), and `<pad>` (fills batches of unequal length and must be ignored by the loss). They are ids that no ordinary text maps to.
3. **Dtype.** Token ids must be integer tensors (`torch.long`, i.e. `int64`) because they index rows of an embedding matrix, and `F.cross_entropy` requires `long` class targets.

```python
import torch

class CharTokenizer:
    def __init__(self, text, specials=("<pad>", "<bos>", "<eos>", "<unk>")):
        self.itos = list(specials) + sorted(set(text))
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = (self.stoi[s] for s in specials)

    def __len__(self):
        return len(self.itos)

    def encode(self, s, add_bos=False, add_eos=False):
        ids = [self.stoi.get(c, self.unk) for c in s]
        if add_bos: ids = [self.bos] + ids
        if add_eos: ids = ids + [self.eos]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids, skip_special=True):
        out = []
        for i in ids.tolist():
            if skip_special and i in (self.pad, self.bos, self.eos):
                continue
            out.append(self.itos[i])
        return "".join(out)

tok = CharTokenizer("the electron moves through the barrier.\n")
print("vocab size:", len(tok))
x = tok.encode("the barrier moves.", add_bos=True, add_eos=True)
print(x.dtype, x.tolist())
print(repr(tok.decode(x)))
y = tok.encode("thé")                  # 'é' was never seen
print(y.tolist(), repr(tok.decode(y)))

# batching unequal sequences: pad on the right, build a mask
seqs = [tok.encode(s, add_eos=True) for s in ["the", "electron", "moves"]]
batch = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tok.pad)
mask = batch != tok.pad
print(batch.shape, mask.sum(1).tolist())
```

**What you should see.** The vocabulary has 23 entries: 4 specials plus 19 distinct characters of the training string. The encoded sentence is `torch.int64` and starts with `<bos>` = 1 and ends with `<eos>` = 2; decoding skips them and returns `'the barrier moves.'`. The unseen "é" becomes `<unk>` = 3, so `"thé"` decodes to `'th<unk>'`: information was lost. The padded batch has shape `(3, 9)` and the mask counts 4, 9 and 6 real tokens (each word plus its `<eos>`).

`pad_sequence` (from [Chapter 14](14-rnns.md)) right-pads to the longest sequence; the boolean `mask` records which positions are real. When such a batch is used for training, the targets at padded positions are set to `-100`, the default `ignore_index` of `F.cross_entropy`, so they contribute neither loss nor gradient (16.4 and Exercise 16.11).

!!! warning "The unknown-token trap"
    With an `<unk>` token, `decode(encode(s)) != s` for unseen characters, silently. If your evaluation text contains symbols missing from training, a character model with `<unk>` can even get an *unfairly low* loss, because predicting a single `<unk>` is easy. Byte-level tokenizers remove the problem entirely.

---

## 16.3 Byte-pair encoding from scratch

Characters make sequences long: attention cost grows like $T^2$ and each step carries little information. Words make the vocabulary huge and leave rare words as `<unk>`. **Byte-pair encoding** (BPE; Sennrich, Haddow and Birch, 2016, adapting a 1994 compression algorithm by Gage) interpolates: start from a small base alphabet and repeatedly **merge the most frequent adjacent pair** into a new token.

**Byte-level BPE** (used by GPT-2 and most modern LMs) starts from the 256 possible byte values of the UTF-8 encoding, so *every* string is representable and there is no `<unk>`. Training:

1. Pre-tokenize: split text into chunks (for example, words with their leading space) so merges never cross chunk boundaries. Each chunk becomes a tuple of byte ids; we keep a frequency count of each distinct chunk.
2. Repeat $M$ times: count all adjacent pairs (weighted by chunk frequency); take the most frequent pair $(a,b)$; create a new id $256+k$; replace every occurrence of $(a,b)$ by it.
3. The result is an ordered list of merges; the order is the merge **rank**.

Encoding a new string applies merges in rank order: repeatedly find the adjacent pair with the lowest rank among the learned merges and merge it, until no learned pair remains. Decoding maps every id to its byte string and concatenates, then decodes UTF-8.

```python
import re
from collections import Counter

text = ("Electrons in a crystal move through a periodic potential. The periodic "
        "potential of the lattice opens band gaps, and the band gaps decide whether "
        "the crystal is a metal or an insulator. In a metal the electrons near the "
        "Fermi level move freely; in an insulator the electrons are locked in filled "
        "bands. Doping an insulator adds electrons or holes, and the doped crystal "
        "can conduct. Temperature excites electrons across small gaps, so a "
        "semiconductor conducts better when it is warm.")

PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

def pretokenize(s):
    return [tuple(w.encode("utf-8")) for w in PAT.findall(s)]

def merge(seq, pair, new_id):
    out, i = [], 0
    while i < len(seq):
        if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(seq[i]); i += 1
    return tuple(out)

def train_bpe(text, n_merges):
    words = Counter(pretokenize(text))
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for k in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))  # deterministic ties
        new_id = 256 + k
        merges[best] = new_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        words = Counter({merge(w, best, new_id): f for w, f in words.items()})
    return merges, vocab

def encode(s, merges):
    out = []
    for w in pretokenize(s):
        w = list(w)
        while len(w) > 1:
            ranked = [(merges.get(p, float("inf")), i) for i, p in enumerate(zip(w, w[1:]))]
            r, i = min(ranked)
            if r == float("inf"):
                break
            w = w[:i] + [r] + w[i + 2:]
        out += w
    return out

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

merges, vocab = train_bpe(text, 40)
first = [vocab[i].decode() for i in list(merges.values())[:10]]
print("first 10 merged tokens:", first)
ids = encode(text, merges)
print(f"bytes: {len(text.encode())}, tokens: {len(ids)}, "
      f"compression: {len(text.encode()) / len(ids):.2f} bytes/token")
for s in ["the doped crystal", "naïve café", "1234567"]:
    e = encode(s, merges)
    print(repr(s), "->", [vocab[i] for i in e], "| round trip:", decode(e, vocab) == s)
```

**What you should see.** The first ten merges are `' a', 'he', ' i', 'ns', ' t', 'al', 'ct', 'le', 'nd', 'ro'`. The paragraph has 483 UTF-8 bytes and encodes to 274 tokens, a compression of 1.76 bytes per token. `'the doped crystal'` splits into `t | he | ␣ | d | op | e | d | ␣c | ry | stal`, `'naïve café'` uses raw bytes `\xc3 \xaf` and `\xc3 \xa9` for the accented letters, and `'1234567'` stays as seven single-digit bytes. All three round trips print `True`.

Look at the pieces. The first merges are the most frequent byte pairs of English-like text (" a", "he", " i", "ns", " t"); after only 40 merges, longer pieces such as "stal", " c" and "op" already exist, and the 483-byte paragraph shrinks to 274 tokens. With thousands of merges, whole frequent words (" the", " electrons") become single tokens. Non-ASCII characters like "ï" and "é" are represented as **two bytes each** (UTF-8 encodes them as `0xC3 0xAF` and `0xC3 0xA9`), and the round trip still succeeds: no `<unk>` is ever needed. Numbers fall back to individual digit bytes because our training text had none; real tokenizers often split digits explicitly to make arithmetic easier to learn.

Several details deserve attention:

- **Pre-tokenization regex.** Our pattern attaches a leading space to words (" crystal"), as GPT-2 does, so "crystal" at the start of a line and " crystal" mid-sentence are *different* tokens. That is a deliberate trade-off: spaces disappear into tokens and sequences get shorter.
- **Tie-breaking.** When two pairs are equally frequent, `max` must break ties deterministically; otherwise two training runs produce different vocabularies.
- **Encoding by rank, not by greedy longest match.** Applying merges in learned order reproduces the segmentation the model saw during training. A greedy longest-match encoder can give a different (sometimes shorter) segmentation the model has never seen.
- **Complexity.** Our trainer recounts all pairs after each merge: $O(M\cdot N)$. Production trainers (for example the Rust `tokenizers` library) update pair counts incrementally with a priority queue.

```python
# no-check
# Library equivalents (not installed in the course environment).
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(vocab_size=1000, special_tokens=["<|endoftext|>"])
tok.train_from_iterator([text], trainer=trainer)
print(tok.encode("the doped crystal").tokens)

import tiktoken                       # OpenAI's fast BPE encoder (inference only)
enc = tiktoken.get_encoding("gpt2")
print(enc.encode("the doped crystal"))
```

!!! warning "Tokenization artifacts become model behavior"
    Models see tokens, not letters. If "strawberry" is one token, counting its letters requires the model to have memorized the spelling of that token. Arithmetic suffers when numbers are chunked inconsistently ("1234" → "123","4" but "1235" → "12","35"). Trailing spaces in prompts change the token sequence ("Answer: " vs "Answer:") and can visibly change outputs. When an LM behaves oddly on strings, **look at the tokens first**.

!!! tip "Choosing a vocabulary size"
    Larger $V$ shortens sequences (cheaper attention, longer effective context) but enlarges the embedding and output matrices ($2Vd$ parameters if untied) and spreads training data over more rare tokens. Typical choices: 256 (bytes) for small experiments, 32k–50k for monolingual models, 100k–260k for multilingual models.

---

## 16.4 From a token stream to training examples

A decoder-only LM is trained on **next-token prediction at every position at once**. Take a window of $T+1$ consecutive tokens $w_0,\dots,w_T$; the input is $x=(w_0,\dots,w_{T-1})$ and the target is the same window shifted by one, $y=(w_1,\dots,w_T)$. A causal model produces $T$ predictions from one forward pass, so a batch of $B$ windows gives $B\cdot T$ training signals. This "teacher forcing on every prefix" is what makes transformer LM training so efficient.

Design choices:

- **Random windows** (sample a start offset uniformly) give a different alignment every epoch and are the usual choice for small corpora. **Sequential non-overlapping chunks** are simpler for one pass over huge data.
- **Split train/validation by position or by document**, never by random windows from the same stream: overlapping windows would leak validation text into training.
- **Document boundaries.** When packing many documents into one stream, insert an `<eos>` separator. With plain causal attention, a window can then attend across documents; this is usually harmless, but you can use a block-diagonal ("document") mask if it matters.
- **Padding.** If you instead pad variable-length examples, set targets at padded positions to `-100` so `F.cross_entropy` ignores them.

```python
import torch
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(0)

class NextTokenDataset(Dataset):
    """Random-offset windows over a 1-D tensor of token ids."""
    def __init__(self, ids, block_size, n_samples):
        self.ids, self.T, self.n = ids, block_size, n_samples
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        start = torch.randint(len(self.ids) - self.T - 1, (1,)).item()
        w = self.ids[start:start + self.T + 1]
        return w[:-1], w[1:]

ids = torch.arange(100)           # a fake token stream: 0, 1, 2, ..., 99
ds = NextTokenDataset(ids, block_size=8, n_samples=64)
dl = DataLoader(ds, batch_size=4)
x, y = next(iter(dl))
print(x.shape, y.shape, x.dtype)
print(x[0].tolist())
print(y[0].tolist())
print("y is x shifted:", torch.equal(x[:, 1:], y[:, :-1]))

# Padding + ignore_index: the loss only counts real target positions
logits = torch.randn(2, 5, 10)
targets = torch.tensor([[1, 2, 3, -100, -100], [4, 5, 6, 7, 8]])
loss = torch.nn.functional.cross_entropy(logits.view(-1, 10), targets.view(-1))
manual = torch.nn.functional.cross_entropy(logits.view(-1, 10)[targets.view(-1) != -100],
                                           targets.view(-1)[targets.view(-1) != -100])
print(f"loss with ignore_index: {loss:.4f}, manual mean over 8 real targets: {manual:.4f}")
```

**What you should see.** `x` and `y` both have shape `(4, 8)` and dtype `torch.int64`; the first window is `[14, ..., 21]` and its target `[15, ..., 22]` (random offset 14 with seed 0), and `y is x shifted: True`. The masked loss and the manual mean over the 8 real targets agree exactly: 3.0740 and 3.0740.

The two losses agree: with the default `reduction="mean"`, `F.cross_entropy` averages over the **non-ignored** positions only (the denominator is 8, not 10). Keep this in mind when you accumulate gradients over micro-batches with different numbers of real tokens ([Chapter 10](10-training-loop.md)): averaging per-micro-batch means is then not the same as the mean over all tokens. Large-scale trainers sum token losses and divide by the global token count.

!!! warning "Randomness inside `__getitem__`"
    Our dataset draws a random offset inside `__getitem__`. With `num_workers > 0`, each worker process gets its own seed from the DataLoader (PyTorch seeds the torch RNG per worker), so this is safe for torch's generator, but code that uses NumPy's global RNG inside workers can produce *identical* windows in every worker. Prefer `torch.randint` or seed NumPy in `worker_init_fn` ([Chapter 9](09-data-pipelines.md)).

---

## 16.5 A neural bigram model: embeddings as lookup tables

The smallest neural LM predicts the next token from the current token alone: logits $= W[x_t]$, where $W\in\mathbb R^{V\times V}$ is a table. In PyTorch this is literally `nn.Embedding(V, V)`: an embedding is a lookup of a row of a learnable matrix, mathematically identical to multiplying a one-hot vector by the matrix but without materializing the one-hot vector.

Trained by maximum likelihood, the optimum is $\mathrm{softmax}(W[a])_b = \text{count}(a,b)/\text{count}(a)$: the neural bigram *converges to the count bigram* (without smoothing, unless we add weight decay, which acts like a prior that pulls logits toward equal values, much as add-$\alpha$ smoothing does). This is a useful sanity check for any LM training pipeline: a bigram model must reach the bigram loss.

`F.cross_entropy` accepts logits in two layouts: `(N, C)` with targets `(N,)`, or `(N, C, d1, ...)` with targets `(N, d1, ...)`. For sequences, the class dimension must come **second**: `(B, V, T)`, not `(B, T, V)`. Most LM code flattens to `(B*T, V)` instead.

```python
import math, random
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

text = make_corpus()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(ids)); train, val = ids[:n], ids[n:]

# count bigram without smoothing (the MLE the neural model should reach)
counts = torch.zeros(V, V).index_put_((train[:-1], train[1:]), torch.ones(n - 1), accumulate=True)
p = counts / counts.sum(1, keepdim=True)
train_mle = -p[train[:-1], train[1:]].log().mean().item()

model = nn.Embedding(V, V)                 # row a = logits for the token after a
opt = torch.optim.Adam(model.parameters(), lr=0.1)
N = counts.sum()
for step in range(301):
    # The bigram NLL depends on the data only through the counts (sufficient
    # statistics): mean NLL = -sum_ab counts[a,b] * log softmax(W[a])_b / N.
    # This is exactly the token-level cross-entropy, but costs V*V, not n.
    logp = F.log_softmax(model.weight, dim=1)
    loss = -(counts * logp).sum() / N
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  train loss {loss.item():.4f}")
print(f"count-bigram train NLL (the optimum): {train_mle:.4f}")
tok_level = F.cross_entropy(model(train[:-1]), train[1:]).item()
print(f"token-level cross_entropy with the trained table: {tok_level:.4f}")

# (B, V, T) layout gives the same loss as flattening (B*T, V)
x = train[:64].view(2, 32); y = train[1:65].view(2, 32)
lg = model(x)                              # (B, T, V)
a = F.cross_entropy(lg.view(-1, V), y.view(-1))
b = F.cross_entropy(lg.transpose(1, 2), y)  # (B, V, T)
print(f"flattened {a.item():.6f}  vs  (B,V,T) {b.item():.6f}")
```

**What you should see.** The loss drops from 3.7950 at step 0 to 1.9099 at step 100 and 1.9016 at step 300, approaching the count-bigram optimum of 1.8989 (another few hundred steps close the remaining 0.003). Computing the ordinary token-level `F.cross_entropy` with the trained table gives the identical 1.9016, confirming the sufficient-statistics trick. Finally both loss layouts give 2.001480. Note the trick in the training loop: since the bigram loss only depends on how often each pair occurs, we never need to touch the 71,000 training positions inside the loop. Recognizing such sufficient statistics is a classic way to make a likelihood cheap.

!!! warning "The `(B, T, V)` versus `(B, V, T)` bug"
    Passing `(B, T, V)` logits with `(B, T)` targets to `F.cross_entropy` raises an error only when the shapes are inconsistent. If $T$ happens to equal $V$, the call succeeds and silently treats the *time* axis as the class axis. Always flatten explicitly or transpose to `(B, V, T)`.

---
## 16.6 GPT from scratch

A **GPT** (generative pre-trained transformer; Radford et al., 2018, 2019) is a stack of transformer decoder blocks with causal self-attention and no cross-attention. [Chapter 15](15-attention-transformers.md) derived every ingredient; here we assemble them in the form used by GPT-2 and most later decoder-only models:

$$
\begin{aligned}
\mathbf h^{(0)}_t &= E[x_t] + P[t] \qquad (E\in\mathbb R^{V\times d},\ P\in\mathbb R^{T_{\max}\times d})\\
\mathbf a^{(\ell)} &= \mathbf h^{(\ell-1)} + \mathrm{MHA}_{\text{causal}}\big(\mathrm{LN}(\mathbf h^{(\ell-1)})\big)\\
\mathbf h^{(\ell)} &= \mathbf a^{(\ell)} + \mathrm{MLP}\big(\mathrm{LN}(\mathbf a^{(\ell)})\big), \qquad \ell=1,\dots,L\\
\mathbf z_t &= \mathrm{LN}(\mathbf h^{(L)}_t)\,E^{\top} \qquad \text{(weight tying)}
\end{aligned}
$$

Design decisions and their reasons:

- **Pre-norm** (LayerNorm *before* each sublayer, plus a final LayerNorm) keeps an identity path from input to output through the residual stream. Post-norm (the original 2017 transformer) needs learning-rate warmup much more critically and becomes unstable in deep stacks.
- **Causal mask.** Position $t$ may attend only to positions $\le t$; otherwise predicting $x_{t+1}$ from a representation that has seen $x_{t+1}$ would be trivial. We use `F.scaled_dot_product_attention(..., is_causal=True)`, which dispatches to fused kernels (FlashAttention or memory-efficient attention on GPU, an optimized C++ kernel on CPU).
- **Learned absolute positions** $P$ (GPT-2) are the simplest choice; modern models use RoPE ([Chapter 15](15-attention-transformers.md)). Either way the model has a maximum context `block_size`.
- **MLP** with hidden width $4d$ and GELU; modern models often use SwiGLU with width about $\tfrac{8}{3}d$.
- **Weight tying** (Press and Wolf, 2017): the output projection reuses the input embedding matrix, saving $Vd$ parameters and often improving perplexity for small models. In PyTorch this is one assignment, `self.lm_head.weight = self.tok_emb.weight`, which makes both modules share the *same* `Parameter` object.
- **Initialization** (GPT-2): all weights $\mathcal N(0, 0.02^2)$, biases zero, and the output projection of each residual branch scaled by $1/\sqrt{2L}$, because $2L$ branches add into the residual stream and their variances add.

**Parameter count.** Each block has LayerNorms ($2\times 2d$), the QKV projection ($3d^2+3d$), the attention output projection ($d^2+d$) and the MLP ($4d^2+4d$ and $4d^2+d$): $12d^2+13d$ per block. Adding embeddings and the final LayerNorm,

$$
N_{\text{params}} = L(12d^2+13d) + Vd + T_{\max} d + 2d \;\approx\; 12Ld^2 \ \text{(non-embedding, large } d\text{)}.
$$

```python
import math
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

@dataclass
class GPTConfig:
    vocab_size: int = 26
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    dropout: float = 0.0

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head, self.dropout = cfg.n_head, cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.d_model), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.d_model), MLP(cfg)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight            # weight tying
        self.apply(self._init_weights)
        for name, p in self.named_parameters():               # scaled residual init
            if name.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than block_size"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

cfg = GPTConfig()
model = GPT(cfg)
n_params = sum(p.numel() for p in model.parameters())   # tied weight counted once
L, d, V, T = cfg.n_layer, cfg.d_model, cfg.vocab_size, cfg.block_size
formula = L * (12 * d * d + 13 * d) + V * d + T * d + 2 * d
print(f"parameters: {n_params}  formula: {formula}")
print("tied:", model.lm_head.weight is model.tok_emb.weight)

idx = torch.randint(V, (4, T))
tgt = torch.randint(V, (4, T))                      # random targets, independent of idx
logits, loss = model(idx, tgt)
print("logits", tuple(logits.shape), f"initial loss {loss.item():.4f}  ln V = {math.log(V):.4f}")

# causality: changing token 20 must not change logits at positions 0..19
idx2 = idx.clone(); idx2[:, 20] = (idx2[:, 20] + 1) % V
with torch.no_grad():
    d_logits = (model(idx2)[0] - model(idx)[0]).abs().amax(dim=(0, 2))
print("max change at positions <20:", d_logits[:20].max().item(),
      "| at position 20:", round(d_logits[20].item(), 4))

# what goes wrong with the default N(0,1) embedding init and tied weights
bad = GPT(cfg)
nn.init.normal_(bad.tok_emb.weight, 0.0, 1.0)   # nn.Embedding's default init
print(f"initial loss with N(0,1) tied embeddings: {bad(idx, tgt)[1].item():.2f}")
```

**What you should see.** The model has 103,808 parameters, exactly the formula's 103,808, and `tied: True`. Logits have shape `(4, 32, 26)` and the initial loss on random targets is 3.2846, close to $\ln 26 = 3.2581$. The perturbation test prints `0.0` for positions 0–19 and about 0.84 at position 20. With $\mathcal N(0,1)$ tied embeddings the initial loss is about **61**, roughly nineteen times $\ln V$.

Every line of that test is worth internalizing:

- `model.parameters()` yields each `Parameter` once even when it is registered under two names, so the tied matrix is counted once. (`model.state_dict()`, by contrast, contains *both* keys `tok_emb.weight` and `lm_head.weight`, pointing to the same storage; when saving and loading this is handled automatically.)
- The initial loss is close to $\ln V$: with small weights all logits are nearly equal. This is the single most useful check before training any classifier or LM.
- The **perturbation test** proves causality empirically: perturbing input position 20 leaves logits at positions 0–19 *exactly* unchanged (difference 0.0), while position 20 itself changes. Exercise 16.9 does the same with gradients.
- With the default `nn.Embedding` initialization, $\mathcal N(0,1)$, the tied output layer produces logits of size $\sqrt d\approx 8$ times larger than intended, so the initial softmax is extremely peaked and wrong, and the loss starts more than ten times above $\ln V$. Training will recover, but waste many steps and can diverge with larger learning rates.

Chapter 15 showed that `F.scaled_dot_product_attention` with `is_causal=True` is the same as an explicit triangular mask. A two-line check keeps you honest whenever you write your own attention variant:

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
B, H, T, D = 2, 4, 8, 16
q, k, v = torch.randn(3, B, H, T, D).unbind(0)
scores = q @ k.transpose(-2, -1) / D ** 0.5                  # (B, H, T, T)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
manual = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v
fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("max |manual - fused| =", (manual - fused).abs().max().item())
print("row 0 attends only to itself:", scores.masked_fill(mask, float("-inf")).softmax(-1)[0, 0, 0].tolist()[:3])
```

**What you should see.** The difference is about $2.4\times10^{-7}$ (float32 round-off), and the first query row puts all its weight on key 0: `[1.0, 0.0, 0.0]`.

!!! warning "Forgetting the mask is the classic silent LM bug"
    Without `is_causal=True`, training loss drops spectacularly (often near zero) because every position can read its own target, but generation produces garbage: at inference the future is not available. If your training loss is "too good to be true", run the perturbation test above.

---

## 16.7 Training the GPT

The training loop follows [Chapter 10](10-training-loop.md); the LM-specific conventions are:

1. **AdamW with two parameter groups.** Weight decay is applied to matrices used in matrix multiplications (all parameters with `p.dim() >= 2`, which includes embeddings in nanoGPT-style code) and *not* to biases or LayerNorm gains, whose decay toward zero has no regularizing meaning and can hurt.
2. **Learning-rate schedule.** Linear warmup for the first few percent of steps (Adam's second-moment estimates are poor at the start, and large early updates destabilize attention logits), then cosine decay to about 10% of the peak.
3. **Gradient clipping** at global norm 1.0 guards against rare loss spikes.
4. **Honest evaluation.** `model.eval()` (disables dropout), `torch.no_grad()`, and an average over several batches, because a single batch loss is noisy.
5. **Betas.** LM practice uses $\beta_2=0.95$ rather than 0.999: a shorter memory for the second moment reacts faster to gradient-scale changes and reduces spikes.

We now train the model of 16.6 on our grammar corpus for 300 steps and compare to the entropy floor of 0.198 nats/char from 16.1.

```python
import math, random, time
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

@dataclass
class GPTConfig:
    vocab_size: int = 26; block_size: int = 32; n_layer: int = 2
    n_head: int = 4; d_model: int = 64; dropout: float = 0.0

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.n_head
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.qkv, self.proj = nn.Linear(c.d_model, 3 * c.d_model), nn.Linear(c.d_model, c.d_model)
        self.fc, self.fc_proj = nn.Linear(c.d_model, 4 * c.d_model), nn.Linear(4 * c.d_model, c.d_model)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.fc_proj(F.gelu(self.fc(self.ln2(x))))

class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_emb, self.pos_emb = nn.Embedding(c.vocab_size, c.d_model), nn.Embedding(c.block_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * c.n_layer) if n.endswith("proj.weight") else 0.02
                nn.init.normal_(p, 0.0, std)
            elif n.endswith("bias"):
                nn.init.zeros_(p)
    def forward(self, idx, targets=None):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.size(1)))
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

text = make_corpus()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]
cfg = GPTConfig(vocab_size=len(chars))
model = GPT(cfg)

def get_batch(split, B=32, T=cfg.block_size):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[i:i + T] for i in ix]), torch.stack([d[i + 1:i + T + 1] for i in ix])

@torch.no_grad()
def estimate_loss(n_batches=10):
    model.eval()
    out = {s: torch.stack([model(*get_batch(s))[1] for _ in range(n_batches)]).mean().item()
           for s in ("train", "val")}
    model.train()
    return out

decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=5e-3, betas=(0.9, 0.95))
max_steps, warmup = 300, 30
def lr_lambda(step):                       # multiplier of the base lr
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (max_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

t0 = time.time()
for step in range(max_steps + 1):
    if step % 100 == 0:
        L = estimate_loss()
        print(f"step {step:3d} | lr {sched.get_last_lr()[0]:.2e} | train {L['train']:.4f} | val {L['val']:.4f}")
    if step == max_steps:
        break
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
print(f"decayed tensors: {len(decay)}, non-decayed: {len(no_decay)}; tokens seen: {max_steps * 32 * 32}")

# sample 120 characters starting from a newline
g = torch.Generator().manual_seed(1)
idx = torch.tensor([[stoi["\n"]]])
model.eval()
with torch.no_grad():
    for _ in range(120):
        logits, _ = model(idx[:, -cfg.block_size:])
        probs = F.softmax(logits[:, -1] / 0.8, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1, generator=g)], dim=1)
print("".join(chars[i] for i in idx[0].tolist()))
```

**What you should see.** The loss starts at 3.31 (≈ $\ln 26$), drops to about 1.04 by step 100 and 0.38 by step 200, and ends at train 0.3196 / val 0.3180 at step 300, with the learning rate ending at $5\times10^{-4}$ (10% of the peak $5\times10^{-3}$). There are 10 decayed tensors (two embedding matrices, the tied head being the same tensor, plus four `Linear` weights per block × 2) and 18 non-decayed ones (biases and LayerNorm parameters). The model saw 307,200 tokens. The sample begins `a phononon aligns with the sample.` followed by `the crystal cools a defect.` and `the lattice aligns with the band gap.`. The training run takes tens of seconds on one CPU core; your exact numbers and sample can differ slightly across PyTorch versions and CPUs.

Three things to read off the log:

1. **Train and validation track each other.** The grammar has only $8^3\times 7$ distinct sentences, and both splits come from the same distribution, so there is no overfitting at this size. On natural text, a growing train–val gap is the signal to add data, dropout or weight decay, or stop.
2. **The floor is not reached, and that is expected.** The true entropy rate (0.198) assumes unlimited context. A window of 32 characters often begins mid-sentence, and the first characters of each window are predicted with almost no context; the loss averaged over all positions therefore sits above the floor even for a perfect model. Long runs with longer windows approach it.
3. **The samples are grammatical**: the model learned the vocabulary, the word order and the punctuation. Sentences that never appear in the training text (new subject–verb–object combinations) are produced because the model learned the *structure*, not a list of sentences.

!!! tip "Speed knobs for real runs"
    On a GPU, the standard accelerations are bf16 autocast, `torch.compile(model)`, `fused=True` in AdamW, a vocabulary padded to a multiple of 64, and FlashAttention through SDPA. These are covered in [Chapter 23](23-performance.md). None of them changes the mathematics above.

!!! warning "Common training bugs specific to LMs"
    - Evaluating with dropout on (forgot `model.eval()`), or forgetting `model.train()` afterwards.
    - Splitting train/val by shuffled windows of one stream: overlapping windows leak text.
    - Feeding sequences longer than `block_size`: the position embedding lookup raises an `IndexError`, so generation loops must crop the context with `idx[:, -block_size:]`.
    - Loss accidentally including padded positions (no `ignore_index`), which rewards predicting `<pad>`.

---

## 16.8 Decoding: from logits to text

At inference the model gives next-token logits $\mathbf z\in\mathbb R^V$; a **decoding strategy** turns them into a choice. All strategies below modify the distribution and then either take the arg-max or sample with `torch.multinomial`.

- **Greedy:** $x=\arg\max_i z_i$. Deterministic, often repetitive (loops like "the the the").
- **Temperature** $\tau$: $p_i\propto e^{z_i/\tau}$. $\tau\to 0$ recovers greedy, $\tau=1$ the model distribution, $\tau>1$ flattens toward uniform. The entropy of $\mathrm{softmax}(\mathbf z/\tau)$ increases monotonically with $\tau$ (it is the thermodynamic entropy of a Boltzmann distribution with energies $-z_i$ at temperature $\tau$).
- **Top-$k$:** keep the $k$ largest logits, set the rest to $-\infty$, renormalize.
- **Top-$p$ (nucleus; Holtzman et al., 2020):** sort probabilities in decreasing order, keep the smallest prefix whose cumulative mass reaches $p$, renormalize. Adapts the number of candidates to the model's confidence: one token when the model is sure, many when it is not.
- **Min-$p$:** keep tokens with $p_i\ge p_{\min}\cdot\max_j p_j$; also confidence-adaptive and cheap (no sort).
- **Repetition penalty** (Keskar et al., 2019): divide positive logits (multiply negative ones) of already generated tokens by a factor $>1$.
- **Beam search** keeps the $b$ best partial sequences by total log-probability; good for tasks with one correct answer (translation), usually bland for open-ended generation (Exercise 16.13).

Order matters in implementations: the usual pipeline is *repetition penalty → temperature → top-$k$ → top-$p$/min-$p$ → sample*.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)

logits = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.5, 0.0, -1.0, -2.0])

def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum().item()

def top_k_filter(logits, k):
    v, _ = torch.topk(logits, k)
    return logits.masked_fill(logits < v[..., -1:], float("-inf"))

def top_p_filter(logits, p):
    sorted_logits, idx = torch.sort(logits, descending=True)
    cum = sorted_logits.softmax(-1).cumsum(-1)
    remove = cum - sorted_logits.softmax(-1) >= p      # mass *before* this token already >= p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, idx, sorted_logits)

def min_p_filter(logits, p_min):
    probs = logits.softmax(-1)
    return logits.masked_fill(probs < p_min * probs.max(-1, keepdim=True).values, float("-inf"))

torch.set_printoptions(precision=3)
for tau in [0.5, 1.0, 2.0]:
    p = F.softmax(logits / tau, dim=-1)
    print(f"tau={tau}: p={p}  entropy={entropy(p):.3f}")
print("top-k=3 :", F.softmax(top_k_filter(logits, 3), -1))
print("top-p=0.9:", F.softmax(top_p_filter(logits, 0.9), -1))
print("min-p=0.1:", F.softmax(min_p_filter(logits, 0.1), -1))

# empirical check: sampling frequencies match the filtered distribution
g = torch.Generator().manual_seed(0)
samples = torch.multinomial(F.softmax(top_k_filter(logits, 3), -1), 10000, replacement=True, generator=g)
print("empirical top-3 frequencies:", torch.bincount(samples, minlength=8)[:4] / 10000)
```

**What you should see.** At $\tau=0.5$ the top token gets 0.653 and the entropy is 0.925 nats; at $\tau=1$, 0.441 and 1.437; at $\tau=2$, 0.287 and 1.832 (monotone in $\tau$). Top-$k$=3 keeps three tokens with renormalized probabilities 0.506, 0.307, 0.186. Top-$p$=0.9 keeps **four** tokens (0.474, 0.287, 0.174, 0.064): the first three hold only 0.871 of the mass, so the fourth is needed to reach 0.9. Min-$p$=0.1 happens to keep the same four (their probabilities exceed $0.1\times0.441$). The empirical frequencies from 10,000 samples, 0.502, 0.311, 0.188 and 0.000, match the filtered distribution.

!!! warning "Edge cases in nucleus sampling"
    The comparison `cum - p_i >= p` (mass *before* token $i$) guarantees that the most likely token is always kept, even when its own probability exceeds $p$. A naive `cum > p` mask removes the token that crosses the threshold and can, for very confident distributions, remove *every* token, producing a row of `-inf` and NaN probabilities. Also note that top-$p$ in batched code must be done per row, which the `sort` + `scatter_` formulation does automatically.

Seeing strategies on real text needs a model; the count bigram of 16.1 is enough to show their qualitative effect and to measure **diversity** with the "distinct-2" metric (fraction of unique character bigrams among all generated bigrams):

```python
import random
import torch, torch.nn.functional as F

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

text = make_corpus()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; V = len(chars)
ids = torch.tensor([stoi[c] for c in text])
counts = torch.zeros(V, V).index_put_((ids[:-1], ids[1:]), torch.ones(len(ids) - 1), accumulate=True)
logits_table = (counts + 0.01).log()            # bigram "model": logits for next char

def generate(n, temperature=1.0, top_k=None, greedy=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    cur, out = stoi["t"], ["t"]
    for _ in range(n):
        z = logits_table[cur].clone()
        if greedy:
            cur = int(z.argmax())
        else:
            z = z / temperature
            if top_k is not None:
                z[z < torch.topk(z, top_k).values[-1]] = float("-inf")
            cur = int(torch.multinomial(F.softmax(z, -1), 1, generator=g))
        out.append(chars[cur])
    return "".join(out)

def distinct2(s):
    bigrams = [s[i:i + 2] for i in range(len(s) - 1)]
    return len(set(bigrams)) / len(bigrams)

for name, kw in [("greedy", dict(greedy=True)), ("tau=0.5", dict(temperature=0.5)),
                 ("tau=1.0", dict(temperature=1.0)), ("tau=1.0, top-k=3", dict(top_k=3)),
                 ("tau=2.0", dict(temperature=2.0))]:
    s = generate(300, **kw)
    print(f"{name:17s} distinct-2={distinct2(s):.3f} | {s[:60]!r}")
```

**What you should see.** Greedy prints `the the the ...` with distinct-2 = 0.013; $\tau=0.5$ gives 0.230, $\tau=1$ gives 0.373, top-$k$=3 gives 0.127, and $\tau=2$ gives 0.447, with visibly odd character pairs. None of the strategies produces grammatical sentences.

The table is the whole story of decoding in miniature. Greedy decoding falls into the cycle "the the the" (distinct-2 of 0.013) because a deterministic map on a finite state space must eventually repeat. Lowering the temperature to 0.5 or truncating to the top 3 candidates makes the text more repetitive (0.230 and 0.127); $\tau=1$ reproduces the model's own statistics (0.373); $\tau=2$ is the most "diverse" (0.447) only because it produces character pairs the corpus never contains ("tutuns", "boo"). Diversity alone is therefore not quality: you want the most diverse text that stays inside the data distribution. Note also that a *bigram* model cannot write the grammar no matter how we decode, which is why the transformer of 16.7 matters: decoding can only redistribute probability the model has learned. For a strong model, the sweet spot for open-ended text is typically $\tau\in[0.7,1.0]$ with top-$p\in[0.9,0.95]$; for code or math, low temperature or greedy.

!!! note "Reproducible sampling"
    Pass a `torch.Generator` to `torch.multinomial` (as above) instead of relying on the global seed: other code that consumes random numbers (dropout in another model, data shuffling) would otherwise change your samples. For batched serving, one generator per request makes results independent of batch composition.

---
## 16.9 The KV cache: fast autoregressive inference

The naive generation loop of 16.7 calls the model on the **whole** prefix for every new token. Step $t$ costs a forward pass over $t$ tokens, so generating $n$ tokens costs $O(n^2)$ token-forwards (and $O(n^3)$ attention work). But in a causal model, the keys and values of positions $<t$ **never change** when new tokens are appended: position $s$ only ever attends to positions $\le s$. We can therefore store them.

A **KV cache** keeps, for every layer, the tensors $K,V\in\mathbb R^{B\times H\times t\times d_h}$ of all past positions. Generation then has two phases:

1. **Prefill.** Run the prompt of length $t_0$ through the model in one parallel pass, storing $K,V$ per layer. This is compute-bound (large matrix multiplications).
2. **Decode.** For each new token, run a forward pass on **one** position: compute its $q,k,v$, append $k,v$ to the cache, attend from the single query to all cached keys. This is memory-bandwidth-bound: per token we read all weights and the whole cache but do little arithmetic.

The positional index of the new token is the current cache length, so with absolute position embeddings (or RoPE) we must pass a `start_pos`.

**Masking subtlety.** For a single query at the latest position no mask is needed: it may attend to everything in the cache. For a *chunk* of $T_q>1$ new queries appended to $T_k-T_q$ cached positions, query $i$ (absolute position $T_k-T_q+i$) may attend keys $j\le T_k-T_q+i$: the mask is a lower-triangular band **aligned to the bottom-right**. PyTorch's `is_causal=True` builds a mask aligned to the **top-left** (`torch.ones(T_q, T_k).tril()`), which is only correct when $T_q=T_k$. For chunked prefill or speculative decoding you must pass an explicit `attn_mask`.

```python
import math, time
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None, causal_flag=False):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(C, dim=2))
        if cache is not None:                          # append to cached keys/values
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        Tk = k.size(2)
        if causal_flag:                                # deliberately wrong for Tq != Tk
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                          # bottom-right aligned causal mask
            mask = torch.ones(T, Tk, dtype=torch.bool).tril(diagonal=Tk - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x)), (k, v)

class TinyGPT(nn.Module):
    def __init__(self, V=32, d=64, h=4, L=2, Tmax=512):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(Tmax, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)

    def forward(self, idx, caches=None, start_pos=0, causal_flag=False):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(start_pos, start_pos + T))
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i], causal_flag)
            new_caches.append(c)
        return self.head(self.ln_f(x)), new_caches

model = TinyGPT().eval()
idx = torch.randint(32, (2, 24))
with torch.no_grad():
    full, _ = model(idx)                               # reference: one pass over 24 tokens
    # prefill 8 tokens, then decode the remaining 16 one at a time
    logits, caches = model(idx[:, :8])
    steps = [logits]
    for t in range(8, 24):
        logits, caches = model(idx[:, t:t + 1], caches, start_pos=t)
        steps.append(logits)
    inc = torch.cat(steps, dim=1)
    print("incremental vs full, max |diff|:", f"{(inc - full).abs().max().item():.2e}")
    print("cache per layer:", tuple(caches[0][0].shape), "(B, H, T, d_head) for K and for V")
    # chunked prefill: 8 tokens, then a chunk of 8 more, with the right and the wrong mask
    _, c8 = model(idx[:, :8])
    good, _ = model(idx[:, 8:16], c8, start_pos=8)
    bad, _ = model(idx[:, 8:16], c8, start_pos=8, causal_flag=True)
    print("chunk with bottom-right mask:", f"{(good - full[:, 8:16]).abs().max().item():.2e}",
          "| with is_causal=True:", f"{(bad - full[:, 8:16]).abs().max().item():.2e}")

    def generate(n_new, use_cache):
        out = idx[:, :8]
        logits, caches = model(out)
        for t in range(n_new):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
            if use_cache:
                logits, caches = model(nxt, caches, start_pos=out.size(1) - 1)
            else:
                logits, _ = model(out)
        return out

    for use_cache in (False, True):                    # warm-up run, then timed run
        generate(10, use_cache)
    t0 = time.perf_counter(); a = generate(300, False); t_nocache = time.perf_counter() - t0
    t0 = time.perf_counter(); b = generate(300, True); t_cache = time.perf_counter() - t0
    print("same tokens with and without cache:", torch.equal(a, b))
    print(f"300 tokens: no cache {t_nocache:.2f} s, cache {t_cache:.2f} s, "
          f"speed-up x{t_nocache / t_cache:.1f}")
```

**What you should see.** Incremental decoding matches the full pass to about $6\times10^{-7}$. The cache of each layer holds K and V of shape `(2, 4, 24, 16)`. The chunked prefill with the bottom-right mask agrees to $2.4\times10^{-7}$, while `is_causal=True` is off by about **0.42** in the logits: a real bug, not round-off. Greedy generation produces identical tokens with and without the cache, and in our run 300 new tokens took 3.68 s without the cache and 0.49 s with it, a 7.5× speed-up. Timings depend on your machine and its load; the gap grows with sequence length, since the uncached loop re-processes an ever longer prefix.

Two lessons. First, the cache is *exact*, not an approximation: incremental decoding reproduces the full forward pass to float32 round-off. Second, the `is_causal=True` shortcut silently gives wrong logits when the query block is shorter than the key block. In real serving code this bug shows up only as slightly worse generations, which makes it very hard to find; an equivalence test like the one above is the cure.

### Cache memory, MQA and GQA

Per sequence the cache stores, for each of $L$ layers, keys and values for every position:

$$
M_{\text{KV}} = 2 \times L \times T \times n_{\text{kv}} \times d_h \times \text{bytes per element}\quad\text{per sequence}.
$$

For a 7B-parameter-class model ($L=32$, $n_{\text{kv}}=32$ heads of $d_h=128$, fp16) at $T=4096$ this is 2 GiB **per sequence**, comparable to a large fraction of the weights. Two architectural changes shrink it:

- **Multi-query attention** (MQA; Shazeer, 2019): all query heads share **one** key/value head, $n_{\text{kv}}=1$.
- **Grouped-query attention** (GQA; Ainslie et al., 2023): $n_{\text{kv}}$ groups, each shared by $H/n_{\text{kv}}$ query heads. With $n_{\text{kv}}=8$ the cache is 4× smaller than MHA with almost the same quality.

In code, GQA computes $n_{\text{kv}}$ key/value heads and repeats each across its group before attention (or lets SDPA do the broadcast with `enable_gqa=True`).

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)

def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch=1, bytes_per=2):
    return 2 * n_layers * batch * seq_len * n_kv_heads * head_dim * bytes_per

GiB = 2 ** 30
for name, n_kv in [("MHA (32 kv heads)", 32), ("GQA (8 kv heads)", 8), ("MQA (1 kv head)", 1)]:
    print(f"{name:18s}: {kv_cache_bytes(32, n_kv, 128, 4096) / GiB:.4f} GiB per sequence")

# GQA: 8 query heads share 2 key/value heads (4 query heads per group)
B, Hq, Hkv, T, D = 2, 8, 2, 10, 16
q = torch.randn(B, Hq, T, D)
k, v = torch.randn(B, Hkv, T, D), torch.randn(B, Hkv, T, D)
k_rep = k.repeat_interleave(Hq // Hkv, dim=1)            # (B, 8, T, D)
v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
y_rep = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
y_gqa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print("repeat_interleave vs enable_gqa, max |diff|:", (y_rep - y_gqa).abs().max().item())
print("query head 5 uses kv head", 5 // (Hq // Hkv))
```

**What you should see.** MHA needs exactly 2.0000 GiB per 4096-token sequence, GQA with 8 kv heads 0.5000 GiB, and MQA 0.0625 GiB (64 MiB). The explicit `repeat_interleave` and SDPA's built-in `enable_gqa=True` agree exactly (difference 0.0), and query head 5 belongs to the group of kv head 1.

Note the grouping convention: with `repeat_interleave`, query heads $0$–$3$ use key/value head 0 and heads $4$–$7$ use head 1, the same convention as `enable_gqa=True`. Using `repeat` instead of `repeat_interleave` would interleave the groups differently (heads 0, 2, 4, 6 on kv head 0) and break compatibility with checkpoints trained the other way.

!!! tip "Beyond a simple cache"
    Production servers go further: **paged attention** (vLLM; Kwon et al., 2023) stores the cache in fixed-size blocks to avoid fragmentation and share prompt prefixes between requests; **sliding-window attention** (Mistral) caps the cache at a window size $W$ with a rolling buffer; **cache quantization** (int8/fp8) halves memory again; **speculative decoding** (Leviathan et al., 2023) drafts several tokens with a small model and verifies them in one chunked pass of the big model, which is exactly where the bottom-right mask above is needed.

---

## 16.10 Evaluating language models

**Held-out likelihood** is the primary metric during pretraining: average NLL (or perplexity, bits per byte) on text that was not trained on. Points to get right:

- **Context at evaluation.** A model with context $T$ evaluated on non-overlapping chunks of length $T$ predicts the first token of each chunk with no context, inflating the loss. The **sliding-window** (strided) evaluation slides a window by a stride $S<T$ and scores only the last $S$ tokens of each window, so each scored token sees at least $T-S$ tokens of context. $S=1$ is exact but costs one forward pass per token; $S=T/2$ is a common compromise. Worked Example 16.1 measures the difference.
- **Tokenizer-independence.** Report bits per byte: $\text{BPB} = \frac{\sum_t -\log_2 p(x_t\mid x_{<t})}{\#\text{UTF-8 bytes}}$.
- **Contamination.** If benchmark text appears in the training data, likelihood and downstream scores overstate generalization. Deduplicate (exact and near-duplicate, for example with MinHash on $n$-grams) between training and evaluation sets.
- **Downstream evaluation.** Multiple-choice benchmarks are scored by comparing the (length-normalized) log-likelihood of each answer continuation; generative tasks by exact match, pass@$k$ for code, or human/model judges. Likelihood and downstream accuracy usually improve together but not always.
- **Calibration.** A well-trained LM's next-token probabilities are typically well calibrated on in-distribution text; instruction tuning often degrades this.

How much context does a dataset reward? For our grammar we can answer with count models of increasing order $n$ (conditioning on the previous $n-1$ characters). This is cheap and is the classical way to bound what a context window buys:

```python
import math, random
from collections import defaultdict, Counter

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

text = make_corpus()
V = len(set(text))
n = int(0.9 * len(text)); train, val = text[:n], text[n:]

def ngram_nll(order, alpha=0.01):
    k = order - 1                                     # context length
    table = defaultdict(Counter)
    for i in range(k, len(train)):
        table[train[i - k:i]][train[i]] += 1
    total = 0.0
    for i in range(k, len(val)):
        c = table.get(val[i - k:i], Counter())
        total -= math.log((c[val[i]] + alpha) / (sum(c.values()) + alpha * V))
    return total / (len(val) - k), len(table)

for order in [1, 2, 3, 4, 6, 8, 12, 16]:
    nll, n_ctx = ngram_nll(order)
    print(f"order {order:2d}: val {nll:.4f} nats/char  ({n_ctx:5d} distinct contexts)")
print(f"entropy floor: {(10 + 0.5 * math.log2(6)) * math.log(2) / (len(text) / text.count(chr(10))):.4f}")
```

**What you should see.** Orders 1 and 2 reproduce the unigram (2.9389) and bigram (1.9006) numbers of 16.1. The loss falls steeply up to order 6 (0.2055) and order 8 (0.2036, within 3% of the floor of 0.1982), then **rises again** for orders 12 and 16 (0.2100 and 0.2595): the number of distinct contexts explodes (4,708 at order 16) and most validation contexts were seen only a few times, so the smoothed estimates become noisy. Notice also that the order-8 table beats our 300-step GPT of 16.7 (0.318) on this deliberately simple, finite grammar; the GPT is far from converged and sees only 32 characters, while the count model has, in effect, memorized every 7-character context. On natural text, where contexts are essentially never repeated exactly, the comparison reverses dramatically.

This is the bias–variance trade-off of context length in its purest form, and the reason neural LMs won: an $n$-gram table needs to have *seen* each context, while a transformer shares statistical strength across contexts through its learned representations and can use long contexts without an exponential table.

---

## 16.11 Scaling considerations

Large-model engineering is largely bookkeeping with a few formulas. With $N$ non-embedding parameters (about $12Ld^2$), a training run on $D$ tokens costs approximately

$$
C_{\text{train}} \approx 6ND \ \text{FLOPs}
$$

($2ND$ for the forward pass, since each parameter takes part in one multiply-add per token, and $4ND$ for the backward pass, which computes gradients with respect to both activations and weights). Attention adds about $6\cdot 2 L T d$ FLOPs per token for context $T$, small unless $T\gtrsim 8d$. **Inference** costs about $2N$ FLOPs per generated token, but at batch size 1 it is limited by memory bandwidth: every token reads all weights once, so tokens/s $\lesssim$ bandwidth / weight bytes.

**Scaling laws.** Kaplan et al. (2020) found the loss falls as a power law in $N$, $D$ and compute over many orders of magnitude. Hoffmann et al. (2022, "Chinchilla") refit the trade-off and found that for a fixed compute budget, parameters and tokens should grow together, roughly **$D\approx 20N$**. Since then, many models are deliberately trained far beyond 20 tokens per parameter, because a smaller model trained longer is cheaper to *serve*.

**Training memory** with Adam in mixed precision: bf16 weights (2 bytes) + bf16 gradients (2) + fp32 master weights (4) + Adam $m$ and $v$ (4 + 4) = **16 bytes per parameter**, before activations. Activations scale with batch × context × $d$ × $L$ and are reduced by activation checkpointing ([Chapter 23](23-performance.md)); the optimizer states are sharded across GPUs by ZeRO/FSDP ([Chapter 24](24-distributed-training.md)).

A neat PyTorch trick for planning: build the model on the **meta device**. Meta tensors carry shapes and dtypes but no data, so a 100-billion-parameter model "instantiates" in milliseconds on a laptop, and you can count parameters exactly.

```python
import math
import torch, torch.nn as nn

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.fc_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

class GPT(nn.Module):
    def __init__(self, V, T, L, d):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

configs = {"GPT-2 small": (50257, 1024, 12, 768), "GPT-2 medium": (50257, 1024, 24, 1024),
           "GPT-2 large": (50257, 1024, 36, 1280), "GPT-2 XL": (50257, 1024, 48, 1600)}
for name, (V, T, L, d) in configs.items():
    with torch.device("meta"):
        m = GPT(V, T, L, d)
    n_total = sum(p.numel() for p in m.parameters())
    n_nonemb = n_total - m.tok.weight.numel() - m.pos.weight.numel()
    print(f"{name:13s} total {n_total/1e6:7.1f} M | non-embedding {n_nonemb/1e6:7.1f} M "
          f"| 12*L*d^2 = {12*L*d*d/1e6:7.1f} M | device {m.tok.weight.device}")

# Compute-optimal budget for GPT-2 small, and what it costs
N = 124_439_808
D = 20 * N
flops = 6 * N * D
peak, mfu = 312e12, 0.40                      # A100 bf16 dense peak, realistic utilization
print(f"Chinchilla tokens: {D/1e9:.2f} B, training FLOPs: {flops:.3e}, "
      f"time on one A100 at 40% MFU: {flops / (peak * mfu) / 3600:.1f} h")
print(f"Adam mixed-precision state: {16 * N / 1e9:.2f} GB; fp16 weights alone: {2 * N / 1e9:.2f} GB")
bw = 2.0e12                                    # bytes/s of HBM bandwidth
for n_b in [7e9, 70e9]:
    print(f"{n_b/1e9:.0f}B model, fp16, batch 1: <= {bw / (2 * n_b):.0f} tokens/s if bandwidth-bound")
```

**What you should see.** GPT-2 small, medium, large and XL come out at 124.4 M, 354.8 M, 774.0 M and 1557.6 M parameters, with non-embedding counts of 85.1 M, 302.3 M, 708.4 M and 1475.6 M, all close to $12Ld^2$ (84.9 M, 302.0 M, 707.8 M, 1474.6 M); every tensor lives on the `meta` device. The compute-optimal budget for GPT-2 small is 2.49 B tokens, $1.858\times10^{18}$ FLOPs, about 4.1 hours on one A100 at 40% utilization. Adam state needs 1.99 GB and the fp16 weights 0.25 GB. A bandwidth-bound 7B fp16 model decodes at most about 143 tokens/s at batch size 1 on 2 TB/s memory, a 70B model about 14.

The meta-device count reproduces the famous "124M" of GPT-2 small exactly (124,439,808), and shows that at this size the embeddings are nearly a third of the model; the $12Ld^2$ rule describes only the non-embedding part, which dominates for large $d$. The cost estimates are deliberately rough (factor-of-two accuracy), which is exactly the precision needed to decide whether an experiment takes an afternoon or a month.

!!! warning "Meta tensors have no data"
    Calling `.item()`, printing values, or running a real forward pass on meta tensors fails or returns meta results. To materialize a meta model, use `model.to_empty(device="cpu")` and then run your initialization (`model.apply(init_fn)`), or load a state dict with `load_state_dict(..., assign=True)`. This is how large checkpoints are loaded without allocating random weights first.

---
## 16.12 Worked examples

### Worked example 16.1 — Train, checkpoint, reload, evaluate with a sliding window, generate

This example strings together everything a small LM project needs: training, a checkpoint that contains *everything* needed to rebuild the model (weights, config and vocabulary), an exact reload check, two evaluation protocols, and nucleus sampling from a prompt.

```python
import io, math, random
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, V, T=32, d=64, h=4, L=2):
        super().__init__()
        self.T = T
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.Sequential(*[Block(d, h) for _ in range(L)])
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, 0, 0.02)
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        return self.head(self.ln_f(self.blocks(x)))

text = make_corpus()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); n = int(0.9 * len(data))
train, val = data[:n], data[n:]
config = dict(V=len(chars), T=32, d=64, h=4, L=2)
model = GPT(**config)
opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-3, total_steps=250, pct_start=0.1)
for step in range(250):
    ix = torch.randint(len(train) - 33, (32,))
    x = torch.stack([train[i:i + 32] for i in ix]); y = torch.stack([train[i + 1:i + 33] for i in ix])
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
print(f"final training-batch loss: {loss.item():.4f}")

# --- checkpoint: weights + config + vocabulary (here to an in-memory buffer) ---
buf = io.BytesIO()
torch.save({"model": model.state_dict(), "config": config, "chars": chars}, buf)
buf.seek(0)
ckpt = torch.load(buf, weights_only=True)
model2 = GPT(**ckpt["config"]); model2.load_state_dict(ckpt["model"]); model2.eval(); model.eval()
probe = val[:32].unsqueeze(0)
print("state_dict keys include both tied names:", "tok.weight" in ckpt["model"], "head.weight" in ckpt["model"])
print("reloaded model identical:", torch.equal(model(probe), model2(probe)))

# --- evaluation: non-overlapping chunks vs sliding window (stride S) ---
@torch.no_grad()
def eval_nll(ids, T=32, stride=None):
    stride = stride or T
    n_targets = len(ids) - 1                      # predict ids[1:] from ids[:-1]
    nll, count, prev_end = 0.0, 0, 0
    for start in range(0, n_targets, stride):
        end = min(start + T, n_targets)
        x, y = ids[start:end], ids[start + 1:end + 1]
        logp = F.log_softmax(model2(x.unsqueeze(0))[0], -1)
        lp = logp.gather(1, y.unsqueeze(1)).squeeze(1)
        new = lp[-(end - prev_end):]              # score only targets not scored before
        nll -= new.sum().item(); count += len(new); prev_end = end
        if end == n_targets:
            break
    return nll / count, count

segment = val[:3001]
for name, s in [("non-overlapping (S=32)", None), ("sliding (S=16)", 16), ("sliding (S=4)", 4)]:
    nll, cnt = eval_nll(segment, stride=s)
    print(f"{name:23s}: {nll:.4f} nats/char over {cnt} tokens, bits/char {nll / math.log(2):.3f}")

# --- generation with top-p from a prompt ---
def sample(prompt, n=80, top_p=0.9, tau=0.8, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([[stoi[c] for c in prompt]])
    with torch.no_grad():
        for _ in range(n):
            z = model2(idx[:, -32:])[0, -1] / tau
            sz, si = torch.sort(z, descending=True)
            p = sz.softmax(-1)
            sz[(p.cumsum(-1) - p) >= top_p] = float("-inf")
            nxt = si[torch.multinomial(sz.softmax(-1), 1, generator=g)]
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return "".join(chars[i] for i in idx[0].tolist())
print(sample("the magnet"))
```

**What you should see.** Training ends at a batch loss of 0.3192. The state dict contains both `tok.weight` and `head.weight` (`True True`) and the reloaded model gives bit-identical logits (`True`). On 3,000 validation characters, non-overlapping chunks give 0.3426 nats/char (0.494 bits/char), the sliding window with stride 16 gives 0.2390 (0.345 bits/char), and stride 4 gives 0.2455 (0.354). Every protocol scores each of the 3,000 targets exactly once. The nucleus sample continues the prompt as `the magnet orders off the sample slowly.` and then `the electron heats the sample baks the barrier.`: mostly grammatical, with telltale errors ("orders off", "baks") of an under-trained model.

Line by line, the key ideas:

- The checkpoint is a plain dictionary. Saving `config` and `chars` next to the weights means the file can rebuild the *whole* pipeline; a checkpoint with only weights is useless when the tokenizer is lost. With `weights_only=True` (the safe default in recent PyTorch), `torch.load` accepts tensors, dicts, lists, strings and numbers, and refuses arbitrary pickled objects.
- The state dict stores the tied matrix under both names; `load_state_dict` assigns both and the tie survives because the new model ties them in `__init__`.
- Sliding-window evaluation gives a much *lower* (more honest) loss than non-overlapping chunks, because no token is predicted with a truncated context of only a few characters. Once every scored token sees at least 16 characters, there is little left to gain for this model: stride 4 is not better than stride 16 here (it scores only window positions 28–31, which this briefly trained model does not predict any better than positions 16–31). The stride trades accuracy for compute: stride 4 needs 8 times as many forward passes as stride 32. Always report the protocol together with the number.

### Worked example 16.2 — BPE versus characters, compared fairly

Does a BPE tokenizer help a bigram model on our corpus? Comparing per-token losses would be meaningless, so we compare **bits per character** (the corpus is ASCII, so bytes and characters coincide).

```python
import math, random, re
from collections import Counter
import torch

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

def train_bpe(text, n_merges):
    words = Counter(tuple(w.encode()) for w in PAT.findall(text))
    merges = {}
    for k in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))
        merges[best] = 256 + k
        new = Counter()
        for w, f in words.items():
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                    out.append(256 + k); i += 2
                else:
                    out.append(w[i]); i += 1
            new[tuple(out)] += f
        words = new
    return merges

def encode(text, merges):
    ids = []
    for w in PAT.findall(text):
        w = list(w.encode())
        while len(w) > 1:
            r, i = min((merges.get(p, 10**9), i) for i, p in enumerate(zip(w, w[1:])))
            if r == 10**9:
                break
            w[i:i + 2] = [r]
        ids += w
    return ids

def bigram_bits(ids_train, ids_val, alpha=0.01):
    vocab = sorted(set(ids_train) | set(ids_val)); m = {t: i for i, t in enumerate(vocab)}
    a = torch.tensor([m[t] for t in ids_train]); b = torch.tensor([m[t] for t in ids_val])
    V = len(vocab)
    counts = torch.zeros(V, V).index_put_((a[:-1], a[1:]), torch.ones(len(a) - 1), accumulate=True)
    logp = ((counts + alpha) / (counts + alpha).sum(1, keepdim=True)).log()
    return -logp[b[:-1], b[1:]].sum().item() / math.log(2), V

text = make_corpus()
n = int(0.9 * len(text)); tr, va = text[:n], text[n:]
for n_merges in [0, 10, 30, 60]:
    merges = train_bpe(tr, n_merges)
    ids_tr, ids_va = encode(tr, merges), encode(va, merges)
    bits, V = bigram_bits(ids_tr, ids_va)
    print(f"merges {n_merges:2d}: vocab used {V:3d}, val tokens {len(ids_va):5d} "
          f"({len(va) / len(ids_va):.2f} chars/token), bigram {bits / len(va):.4f} bits/char")
```

**What you should see.** Without merges the bigram costs 2.7416 bits/char (the 2.742 of 16.1). With 10, 30 and 60 merges the tokens cover 1.21, 1.47 and 1.76 characters on average, the validation sequence shrinks from 7,897 to 4,477 tokens, and the bigram model improves to 2.1855, 1.5300 and **1.0846 bits/char**, with only 36, 55 and 72 distinct tokens used.

With more merges each token covers more characters, so the *same* bigram model conditions on more text, and bits per character fall dramatically. This is the main reason subword tokenization helps real LMs: a fixed context window of tokens covers several times more text. Note that the vocabulary actually *used* is small, because our grammar has few distinct words; on natural text, merges keep producing new useful tokens for tens of thousands of steps.

### Worked example 16.3 — An autoregressive model of a spin chain, with exact likelihoods

Autoregressive models are not just for text. In statistical physics, a "variational autoregressive network" (Wu, Wang and Zhang, 2019) represents a Boltzmann distribution $p(\mathbf s)\propto e^{-\beta E(\mathbf s)}$ as a product of conditionals, which gives **exact sampling and exact normalized probabilities**, two things Markov-chain Monte Carlo does not give. Here we learn the distribution of an open 1D Ising chain of $N=10$ spins, $E(\mathbf s)=-J\sum_{i}s_is_{i+1}$, from samples, and then compare the learned model with the exact answer on all $2^{10}=1024$ configurations.

For the open chain at zero field, the exact distribution is itself a Markov chain: $s_1=\pm1$ with probability $\tfrac12$ and $s_{i+1}=s_i$ with probability $q=e^{\beta J}/(e^{\beta J}+e^{-\beta J})$, and the partition function is $Z=2\,(2\cosh\beta J)^{N-1}$. The transformer is *not* told any of this.

```python
import math, itertools
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

N, beta, J = 10, 0.8, 1.0
q_same = math.exp(beta * J) / (math.exp(beta * J) + math.exp(-beta * J))

def sample_chain(B):
    s = torch.empty(B, N)
    s[:, 0] = torch.randint(2, (B,)) * 2 - 1
    for i in range(1, N):
        same = torch.rand(B) < q_same
        s[:, i] = torch.where(same, s[:, i - 1], -s[:, i - 1])
    return s

def energy(s):
    return -J * (s[:, :-1] * s[:, 1:]).sum(1)

BOS = 2                                      # tokens: 0 -> spin -1, 1 -> spin +1, 2 -> start

class SpinGPT(nn.Module):
    def __init__(self, d=32, h=2, L=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(3, d), nn.Embedding(N, d)
        layer = nn.TransformerEncoderLayer(d, h, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.head = nn.Linear(d, 2)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(N))
    def log_prob(self, s):                     # s in {-1,+1}^N -> log q(s), exact
        tokens = ((s + 1) / 2).long()
        inp = torch.cat([torch.full((s.size(0), 1), BOS), tokens[:, :-1]], dim=1)
        h = self.enc(self.tok(inp) + self.pos(torch.arange(N)), mask=self.mask, is_causal=True)
        logp = F.log_softmax(self.head(h), -1)
        return logp.gather(2, tokens.unsqueeze(-1)).squeeze(-1).sum(1)

model = SpinGPT()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(301):
    s = sample_chain(256)
    loss = -model.log_prob(s).mean()           # maximum likelihood = minimize NLL
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  NLL {loss.item():.4f} nats/chain")

# exact comparison on all 1024 configurations
all_s = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=N)))
logZ = math.log(2) + (N - 1) * math.log(2 * math.cosh(beta * J))
log_p = -beta * energy(all_s) - logZ
with torch.no_grad():
    log_q = model.log_prob(all_s)
p = log_p.exp()
print(f"sum of q over all configs: {log_q.exp().sum().item():.6f} (exactly normalized)")
print(f"exact entropy H(p) = {-(p * log_p).sum().item():.4f} nats")
print(f"KL(p || q) = {(p * (log_p - log_q)).sum().item():.5f} nats")
# free energy: log Z = log E_q[exp(-beta E) / q], here summed exactly over all configs
logZ_q = torch.logsumexp(-beta * energy(all_s), 0).item()
print(f"log Z exact {logZ:.4f}; brute-force sum {logZ_q:.4f}")
# variational free energy F_q = E_q[E] + T E_q[log q] >= F = -T log Z
q = log_q.exp()
F_var = ((q * energy(all_s)).sum() + (q * log_q).sum() / beta).item()
print(f"F_exact {-logZ / beta:.4f}  <=  F_variational {F_var:.4f}")
# learned conditional probability of keeping the previous spin
with torch.no_grad():
    tokens = torch.cat([torch.full((1, 1), BOS), torch.ones(1, N - 1, dtype=torch.long)], 1)
    h = model.enc(model.tok(tokens) + model.pos(torch.arange(N)), mask=model.mask, is_causal=True)
    p_up = F.softmax(model.head(h), -1)[0, 1:, 1]
print(f"exact P(s_i+1 = s_i) = {q_same:.4f}; learned (after all-up prefixes):",
      [round(x, 3) for x in p_up.tolist()])
```

**What you should see.** The NLL falls from 8.88 nats per chain at initialization (above the $10\ln 2=6.93$ nats of a uniform model, because the default initialization of `nn.TransformerEncoderLayer` is not small) to about 4.71–4.82, fluctuating around the exact entropy $H(p)=4.7672$ nats, since each batch is a fresh sample. The probabilities of all 1024 configurations sum to 1.000000. The KL divergence is 0.00719 nats. The exact $\log Z = 9.5483$ agrees with the brute-force sum, and the variational free energy $-11.9265$ lies just above the exact $-11.9353$, as it must. The learned probability of repeating the previous spin is 0.805–0.827 at every site, against the exact 0.8320.

The points to take away:

1. **Normalization is free.** The sum of $q$ over all $2^{10}$ configurations is 1 to float precision, without ever computing a partition function. That is the defining advantage of autoregressive models over energy-based models.
2. **KL is measurable here** because both $p$ and $q$ are tractable; on large systems one instead monitors the variational free energy, which upper-bounds the true one (the Gibbs–Bogoliubov–Feynman inequality), with the gap equal to $T\,D_{\mathrm{KL}}(q\|p)$.
3. **The model discovered the physics**: its conditional probability of repeating the previous spin approaches the exact $q=e^{\beta J}/(2\cosh\beta J)$, without being told the chain is Markov. Project 16.3 turns this into variational free-energy minimization for the 2D Ising model, where no exact solution is available for comparison at finite field.

---
## 16.13 Exercises with full solutions

**Exercise 16.1 ★ — Unit conversions.** A BPE model reports a validation loss of 2.30 nats per token on a text where tokens average 3.8 UTF-8 bytes. Compute the perplexity, the bits per token and the bits per byte. A byte-level model on the same text reports 0.92 bits per byte. Which model is better?

<details markdown="1"><summary>Solution</summary>

```python
import math
loss_nats = 2.30
bytes_per_token = 3.8
ppl = math.exp(loss_nats)
bits_per_token = loss_nats / math.log(2)
bpb = bits_per_token / bytes_per_token
print(f"perplexity {ppl:.2f}, bits/token {bits_per_token:.3f}, bits/byte {bpb:.4f}")
print("BPE model better" if bpb < 0.92 else "byte-level model better")
```

Line by line: perplexity is $e^{\mathcal L}$ = 9.97; dividing nats by $\ln 2$ gives 3.318 bits per token; spreading those bits over 3.8 bytes gives 0.8732 bits per byte. The BPE model compresses the text better (0.873 < 0.92 bits/byte), even though its perplexity of about 10 *looks* far worse than any byte-level perplexity ($2^{0.92}\approx1.9$ per byte). This is exactly why perplexities across tokenizers must never be compared directly.

</details>

**Exercise 16.2 ★ — Batches with padding masks and ignored targets.** Using a character tokenizer with `<pad>`=0, `<bos>`=1, `<eos>`=2, build from a list of strings: (a) a right-padded input tensor `x` starting with `<bos>`; (b) a target tensor `y` (the input shifted by one, ending with `<eos>`) with `-100` at padded positions; (c) a boolean attention mask. Verify that `F.cross_entropy` with these targets ignores padding.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
strings = ["cat", "electron", "spin"]
chars = sorted(set("".join(strings)))
stoi = {c: i + 3 for i, c in enumerate(chars)}          # 0,1,2 reserved
PAD, BOS, EOS = 0, 1, 2
seqs = [[BOS] + [stoi[c] for c in s] + [EOS] for s in strings]
L = max(len(s) for s in seqs) - 1                        # inputs drop the last token
x = torch.full((len(seqs), L), PAD)
y = torch.full((len(seqs), L), -100)
for i, s in enumerate(seqs):
    x[i, :len(s) - 1] = torch.tensor(s[:-1])
    y[i, :len(s) - 1] = torch.tensor(s[1:])
mask = x != PAD
print(x); print(y); print(mask.sum(1))
logits = torch.randn(len(seqs), L, len(chars) + 3)
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
keep = y.flatten() != -100
print(f"{loss.item():.6f} == {F.cross_entropy(logits.flatten(0, 1)[keep], y.flatten()[keep]).item():.6f}")
```

Line by line: special ids 0–2 are reserved and characters start at 3. Each sequence is `<bos> chars <eos>`; the input is all but the last token and the target all but the first, so input `<bos>` predicts the first character and the last character predicts `<eos>`. Unused positions keep `PAD` in `x` and `-100` in `y`. The mask counts real input tokens: 4, 9 and 5. The two losses agree (2.940656 both), confirming that `-100` positions are excluded from both numerator and denominator. Note that `x` may contain `PAD` where `y` is `-100`; we never ask the model to *predict* padding.

</details>

**Exercise 16.3 ★ — Top-$k$ edge cases.** Implement `top_k_filter(logits, k)` for a batch of logits `(B, V)` that (a) works when $k\ge V$, (b) keeps *all* tokens tied with the $k$-th largest value, and (c) leaves `-inf` entries alone. Test it.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def top_k_filter(logits, k):
    k = min(k, logits.size(-1))
    kth = torch.topk(logits, k, dim=-1).values[..., -1:]     # (B, 1)
    return logits.masked_fill(logits < kth, float("-inf"))

z = torch.tensor([[1.0, 3.0, 2.0, 2.0, 0.0],
                  [5.0, float("-inf"), 4.0, 1.0, 1.0]])
print(top_k_filter(z, 2))
print(top_k_filter(z, 10))
print(torch.softmax(top_k_filter(z, 2), -1))
```

Line by line: clamping `k` avoids the `RuntimeError` that `torch.topk` raises when `k` exceeds the dimension. The threshold is the $k$-th largest value per row, kept with `[..., -1:]` so it broadcasts over the row. Using `<` (strict) keeps ties: in row 0 with $k=2$ the values 3 and the two 2's all survive (three tokens), which is the convention in most libraries; if you need exactly $k$ tokens, scatter using the `topk` indices instead. `-inf` entries stay `-inf`, and the softmax of a row with some `-inf` entries is still well defined as long as one finite entry remains.

</details>

**Exercise 16.4 ★ — A suspiciously good initial loss.** A colleague checks a freshly initialized tied-embedding GPT with `model(idx, idx)` and is pleased to get a loss of 2.6, *below* $\ln V=3.26$. Explain what is wrong with the check and demonstrate it.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
V, d = 26, 64
for tied in [True, False]:
    emb = nn.Embedding(V, d); head = nn.Linear(d, V, bias=False)
    nn.init.normal_(emb.weight, 0, 0.02); nn.init.normal_(head.weight, 0, 0.02)
    if tied:
        head.weight = emb.weight
    ln = nn.LayerNorm(d)
    idx = torch.randint(V, (8, 32)); other = torch.randint(V, (8, 32))
    logits = head(ln(emb(idx)))                           # a 0-layer "GPT"
    same = F.cross_entropy(logits.flatten(0, 1), idx.flatten()).item()
    rand = F.cross_entropy(logits.flatten(0, 1), other.flatten()).item()
    print(f"tied={tied}: targets=inputs {same:.3f}, random targets {rand:.3f}, ln V {math.log(V):.3f}")
```

The check uses the *inputs* as targets. With tied weights, the logit for token $j$ at a position holding token $i$ is roughly $\mathrm{LN}(E_i)\cdot E_j$, which is largest for $j=i$ (a vector's best match is itself). So even an untrained model "predicts" its own input, and the loss falls below $\ln V$: here 2.145 with tied weights versus 3.244 untied. Untied weights or random targets give a loss of about $\ln V$, as they should. The correct check uses the real shifted targets (or random targets). The same effect explains why forgetting the shift in the dataset makes tied models learn a trivial copy task very fast.

</details>

**Exercise 16.5 ★★ — Temperature and entropy.** Show that $H(\tau)$, the entropy of $\mathrm{softmax}(\mathbf z/\tau)$, satisfies $\frac{dH}{d\tau}=\frac{\mathrm{Var}_p(\mathbf z)}{\tau^3}\ge0$, and verify it with autograd.

<details markdown="1"><summary>Solution</summary>

Derivation. Let $\beta=1/\tau$, $p_i=e^{\beta z_i}/Z$, $\log Z(\beta)=\log\sum_i e^{\beta z_i}$. Then $H=-\sum_ip_i(\beta z_i-\log Z)=\log Z-\beta\langle z\rangle$. Using $\frac{d\log Z}{d\beta}=\langle z\rangle$ and $\frac{d\langle z\rangle}{d\beta}=\mathrm{Var}(z)$: $\frac{dH}{d\beta}=\langle z\rangle-\langle z\rangle-\beta\,\mathrm{Var}(z)=-\beta\,\mathrm{Var}(z)$. With $\frac{d\beta}{d\tau}=-1/\tau^2$: $\frac{dH}{d\tau}=\beta\,\mathrm{Var}(z)/\tau^2=\mathrm{Var}(z)/\tau^3$. This is the statistical-mechanics identity "heat capacity = energy variance", in disguise.

```python
import torch
z = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.5, 0.0, -1.0, -2.0], dtype=torch.float64)
for t in [0.5, 1.0, 2.0]:
    tau = torch.tensor(t, dtype=torch.float64, requires_grad=True)
    p = torch.softmax(z / tau, -1)
    H = -(p * p.log()).sum()
    (dH,) = torch.autograd.grad(H, tau)
    var = (p * z**2).sum() - (p * z).sum() ** 2
    print(f"tau={t}: autograd dH/dtau = {dH.item():.6f}, Var/tau^3 = {(var / t**3).item():.6f}")
```

Line by line: float64 makes the comparison clean; `torch.autograd.grad` differentiates the entropy with respect to the scalar temperature; the variance is computed under the tempered distribution $p$. The two columns agree to all printed digits at every temperature, and both are positive, so heating always increases entropy.

</details>

**Exercise 16.6 ★★ — Streaming decode.** When an LM streams byte-level tokens one at a time, a token may end in the middle of a multi-byte UTF-8 character. Show that decoding token by token produces replacement characters, and write a streaming decoder that emits text only when complete characters are available.

<details markdown="1"><summary>Solution</summary>

```python
import codecs
text = "naïve café ⚛"
byte_tokens = [bytes([b]) for b in text.encode("utf-8")]     # worst case: one byte per token

naive = "".join(t.decode("utf-8", errors="replace") for t in byte_tokens)
print("naive :", naive)

dec = codecs.getincrementaldecoder("utf-8")()
pieces = [dec.decode(t) for t in byte_tokens] + [dec.decode(b"", final=True)]
print("stream:", "".join(pieces))
print("empty pieces while waiting for continuation bytes:", sum(p == "" for p in pieces[:-1]))
```

Line by line: we simulate the worst case where every token is a single byte. Decoding each token independently turns each incomplete multi-byte sequence into U+FFFD replacement characters ("ï" is 2 bytes, "⚛" is 3 bytes). The incremental decoder from `codecs` buffers incomplete sequences and returns `""` until the character is complete; `final=True` flushes at the end (raising, or replacing, if the stream ended mid-character). It returned 4 empty pieces: one each for "ï" and "é", two for "⚛". Every real LM server needs this logic.

</details>

**Exercise 16.7 ★★ — A robust `configure_optimizers`.** Write a function that splits a model's parameters into decay / no-decay groups by *module type* (decay `Linear` and `Embedding` weights; never decay biases, `LayerNorm` or `Embedding` used as positions if requested), handles tied weights, and asserts every parameter lands in exactly one group.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn

class Tiny(nn.Module):
    def __init__(self, V=30, d=16, T=8):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

def configure_optimizers(model, wd=0.1, lr=1e-3, decay_pos=False):
    decay, no_decay = set(), set()
    for mn, m in model.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            if pn == "bias" or isinstance(m, nn.LayerNorm):
                no_decay.add(id(p))
            elif mn == "pos" and not decay_pos:
                no_decay.add(id(p))
            else:
                decay.add(id(p))
    params = {id(p): p for p in model.parameters()}        # deduplicates tied weights
    assert not (decay & no_decay), "parameter in both groups"
    assert decay | no_decay == set(params), "parameter in no group"
    groups = [{"params": [params[i] for i in decay], "weight_decay": wd},
              {"params": [params[i] for i in no_decay], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)

opt = configure_optimizers(Tiny())
for g in opt.param_groups:
    print(g["weight_decay"], sorted(p.numel() for p in g["params"]))
```

Line by line: iterating over modules lets us decide by module type. `named_parameters(recurse=False)` lists only the module's own parameters. Python's `id` identifies the parameter object, so the tied matrix (registered under both `tok` and `head`) collapses into one entry; with a list instead of a set it would appear twice, and PyTorch raises "some parameters appear in more than one parameter group". The two assertions catch any parameter that is in both or neither group, the most common silent bug in hand-written optimizer setups. The decayed group holds the 480-element tied matrix and the 256-element `fc` weight; the other group holds the position table (128), the `LayerNorm` weight and bias (16 each) and the `fc` bias (16).

</details>

**Exercise 16.8 ★★ — Warmup plus cosine, two ways.** Implement the schedule of 16.7 with `LambdaLR` and with `SequentialLR(LinearLR, CosineAnnealingLR)`. Print both at steps 0, 9, 10, 55, 99 for 100 steps, 10 warmup steps, peak 1e-3, floor 1e-4. Explain any off-by-one difference.

<details markdown="1"><summary>Solution</summary>

```python
import math, torch
from torch.optim.lr_scheduler import LambdaLR, LinearLR, CosineAnnealingLR, SequentialLR

steps, warm, peak, floor = 100, 10, 1e-3, 1e-4
def make_opt():
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=peak)

def lam(s):
    if s < warm:
        return (s + 1) / warm
    prog = (s - warm) / (steps - warm)
    return (floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * prog))) / peak

o1 = make_opt(); s1 = LambdaLR(o1, lam)
o2 = make_opt()
s2 = SequentialLR(o2, [LinearLR(o2, start_factor=1 / warm, end_factor=1.0, total_iters=warm - 1),
                       CosineAnnealingLR(o2, T_max=steps - warm, eta_min=floor)], milestones=[warm])
rows = []
for s in range(steps):
    if s in (0, 9, 10, 55, 99):
        rows.append((s, s1.get_last_lr()[0], s2.get_last_lr()[0]))
    o1.step(); s1.step(); o2.step(); s2.step()
for s, a, b in rows:
    print(f"step {s:2d}: LambdaLR {a:.3e}   SequentialLR {b:.3e}")
```

Line by line: the lambda returns a *multiplier* of the base learning rate, so the cosine part is divided by `peak`. `LinearLR` ramps the factor from $1/10$ to 1 over `total_iters=9` steps so that step 9 reaches the peak, matching `(s+1)/warm`. At the milestone, `SequentialLR` hands over to `CosineAnnealingLR`, which starts at the peak at step 10 and reaches the floor after `T_max` steps. Both columns agree at all printed steps (1e-4 at step 0, the peak 1e-3 at steps 9 and 10, 5.5e-4 at step 55, and about 1.03e-4 at step 99). Calling `opt.step()` before `scheduler.step()` is the required order; reversing it triggers a warning and skips the first value.

</details>

**Exercise 16.9 ★★ — Proving causality with gradients.** For the GPT of 16.6 (or any causal model), compute $\partial\, \mathrm{sum}(\mathbf z_t)/\partial \mathbf h^{(0)}_s$ for a fixed $t$ and every input position $s$, and show it is exactly zero for $s>t$.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.manual_seed(0)
d, T = 32, 10
layer = nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
mask = nn.Transformer.generate_square_subsequent_mask(T)
h0 = torch.randn(1, T, d, requires_grad=True)
out = layer(h0, src_mask=mask, is_causal=True)
t = 4
out[0, t].sum().backward()
print([round(g, 4) for g in h0.grad[0].norm(dim=-1).tolist()])
```

Line by line: we treat the input embeddings `h0` as the leaf so we can read gradients per position. `generate_square_subsequent_mask` returns a float mask with `-inf` above the diagonal; passing `is_causal=True` as a hint lets PyTorch use a fused kernel. After backpropagating from position 4 only, the gradient norm is non-zero for positions 0–4 and exactly 0.0 for 5–9. This is a stronger test than the perturbation test (it checks *every* direction of the input at once) and is cheap enough to put in a unit test.

</details>

**Exercise 16.10 ★★ — Repetition penalty.** Implement the CTRL repetition penalty for a batch: for every token id that appears in each row's history, divide its logit by $\theta$ if positive, multiply if negative. Use `gather`/`scatter_` (no Python loops over the vocabulary).

<details markdown="1"><summary>Solution</summary>

```python
import torch

def repetition_penalty(logits, history, theta=1.3):
    # logits: (B, V); history: (B, T) token ids (duplicates allowed)
    picked = logits.gather(1, history)                          # (B, T)
    picked = torch.where(picked > 0, picked / theta, picked * theta)
    return logits.scatter(1, history, picked)

logits = torch.tensor([[2.0, -1.0, 0.5, 3.0],
                       [1.0, 1.0, -2.0, 0.0]])
history = torch.tensor([[0, 1, 1], [2, 2, 3]])
print(repetition_penalty(logits, history))
```

Line by line: `gather` reads the logits of every token in the history (a repeated id is read several times, harmlessly). `torch.where` applies the asymmetric rule, which always *lowers* the probability of the token: dividing a positive logit or multiplying a negative one by $\theta>1$ both move it down. `scatter` writes the new values back; duplicate indices write the same value, so the result is deterministic. Row 0: token 0 goes from 2.0 to 1.5385, token 1 from −1.0 to −1.3; row 1: token 2 from −2.0 to −2.6, token 3 stays 0.0 (zero is a fixed point of the rule). Tokens not in the history are untouched.

</details>

**Exercise 16.11 ★★ — Loss only on the response.** In supervised fine-tuning, each example is `prompt + response`, and the loss should count only response tokens. Given a packed batch and prompt lengths, build the targets and verify the loss equals the mean NLL of response tokens only.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
V = 20
seqs = [torch.tensor([5, 6, 7, 1, 2, 3]), torch.tensor([8, 9, 4, 4])]
prompt_len = [3, 2]                                   # first tokens of each sequence are prompt
T = max(len(s) for s in seqs) - 1
x = torch.zeros(2, T, dtype=torch.long); y = torch.full((2, T), -100)
for i, (s, p) in enumerate(zip(seqs, prompt_len)):
    x[i, :len(s) - 1] = s[:-1]
    tgt = s[1:].clone()
    tgt[:p - 1] = -100                                # targets that are still prompt tokens
    y[i, :len(s) - 1] = tgt
print(y)
logits = torch.randn(2, T, V)
loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
logp = F.log_softmax(logits, -1)
manual = -torch.stack([logp[0, 2, 1], logp[0, 3, 2], logp[0, 4, 3],
                       logp[1, 1, 4], logp[1, 2, 4]]).mean()
print(f"{loss.item():.6f} vs manual {manual.item():.6f}")
```

Line by line: target position $j$ holds token $j+1$ of the sequence; target positions $0,\dots,p-2$ correspond to tokens $1,\dots,p-1$, which are still part of the prompt, so they become `-100`. The first response token (index $p$) is predicted at position $p-1$ and *is* trained. For sequence 0 (prompt `5 6 7`) the trained targets are `1, 2, 3`; for sequence 1 (prompt `8 9`) they are `4, 4`, and the rest is padding. The manual average over those five log-probabilities equals the masked loss.

</details>

**Exercise 16.12 ★★★ — Beam search.** Implement beam search for the count bigram model of 16.1 (maximize the total log-probability of a 10-character continuation of "q") and compare with greedy decoding for beam widths 1, 2, 4, 8. Is a wider beam always at least as good?

<details markdown="1"><summary>Solution</summary>

```python
import random, torch

def make_corpus(n_sentences=2000, seed=0):
    rng = random.Random(seed)
    subj = ["the electron", "a photon", "the lattice", "every spin",
            "the crystal", "a phonon", "the magnet", "our model"]
    verb = ["moves through", "scatters off", "couples to", "aligns with",
            "heats", "cools", "orders", "breaks"]
    obj = ["the barrier", "a defect", "the field", "its neighbor",
           "the surface", "the band gap", "a domain wall", "the sample"]
    adv = ["slowly", "quickly", "at low temperature", "under strain",
           "in two dimensions", "without loss"]
    out = []
    for _ in range(n_sentences):
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)}"
        if rng.random() < 0.5:
            s += " " + rng.choice(adv)
        out.append(s + ".")
    return "\n".join(out) + "\n"

text = make_corpus()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; V = len(chars)
ids = torch.tensor([stoi[c] for c in text])
counts = torch.zeros(V, V).index_put_((ids[:-1], ids[1:]), torch.ones(len(ids) - 1), accumulate=True)
logp = ((counts + 0.01) / (counts + 0.01).sum(1, keepdim=True)).log()

def beam_search(start, steps, width):
    beams = [(0.0, [start])]
    for _ in range(steps):
        cand = []
        for score, seq in beams:
            top = torch.topk(logp[seq[-1]], width)
            cand += [(score + s.item(), seq + [i.item()]) for s, i in zip(top.values, top.indices)]
        beams = sorted(cand, key=lambda c: -c[0])[:width]
    return beams[0]

for w in [1, 2, 4, 8]:
    score, seq = beam_search(stoi["q"], 10, w)
    print(f"width {w}: log p = {score:8.3f} | {''.join(chars[i] for i in seq)!r}")
```

Line by line: each beam is (total log-probability, token list). Every beam proposes its `width` best extensions (more are never needed, since only `width` survive), the candidates are pooled, and the best `width` are kept. Width 1 is greedy decoding. Greedy decoding gives `'qur the the'` with $\log p=-9.97$; width 8 finds `'qury.\nthe t'` with $-8.80$, a better sequence that greedy missed because its first step ("y" after "qur") was not locally the best. But width 2 returns `'qurs the th'` with $-10.45$, **worse than greedy**: beam search is not monotone in the beam width, because a wider beam can keep a different set of prefixes that later turn out worse, and it is never guaranteed to find the global optimum. Note also that all outputs are repetitive ("the the"): the most probable string is rarely the most natural one, which is why open-ended generation samples rather than maximizes.

</details>

**Exercise 16.13 ★★★ — Batched generation with left padding.** Generate greedily from three prompts of different lengths in **one batch** using a causal model with learned positions. Use left padding, a key-padding mask combined with the causal mask, and position ids computed from the mask. Verify that each row equals generating from that prompt alone.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
V, d, H, Tmax, PAD = 16, 32, 4, 64, 0

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(Tmax, d)
        self.qkv, self.proj, self.head = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, V)
    def forward(self, idx, pad_mask):                       # pad_mask: True for real tokens
        B, T = idx.shape
        pos = (pad_mask.long().cumsum(1) - 1).clamp_min(0)   # 0 at the first real token
        x = self.tok(idx) + self.pos(pos)
        q, k, v = (t.view(B, T, H, d // H).transpose(1, 2) for t in self.qkv(x).split(d, 2))
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        allowed = causal & pad_mask[:, None, None, :]        # (B, 1, T, T)
        allowed = allowed | torch.eye(T, dtype=torch.bool)   # padded queries attend to themselves
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.head(x + self.proj(y.transpose(1, 2).reshape(B, T, d)))

@torch.no_grad()
def generate(model, prompts, n_new):
    L = max(len(p) for p in prompts)
    idx = torch.full((len(prompts), L), PAD)
    mask = torch.zeros(len(prompts), L, dtype=torch.bool)
    for i, p in enumerate(prompts):                          # left padding
        idx[i, L - len(p):] = torch.tensor(p); mask[i, L - len(p):] = True
    for _ in range(n_new):
        nxt = model(idx, mask)[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], 1)
        mask = torch.cat([mask, torch.ones_like(nxt, dtype=torch.bool)], 1)
    return [row[m].tolist() for row, m in zip(idx, mask)]

model = Tiny().eval()
prompts = [[3, 4, 5, 6, 7], [8, 9], [10, 11, 12]]
batched = generate(model, prompts, 6)
single = [generate(model, [p], 6)[0] for p in prompts]
for b, s in zip(batched, single):
    print(b, "==" if b == s else "!=", s)
```

Line by line: **left** padding puts every prompt's last token in the last column, so the next-token logits of the whole batch are read from `[:, -1]`. Positions come from the cumulative sum of the mask, so the first *real* token always has position 0 regardless of padding; using `arange(T)` instead would shift positions and change the outputs. The attention mask is the AND of causal and key-padding masks. Padded *queries* would otherwise have no allowed key at all: a manual softmax over a row of `-inf` gives NaN, and fused kernels differ in what they return for such rows (the CPU kernel in PyTorch 2.x returns zeros), so we let them attend to themselves to keep everything well defined; their outputs are never used. All three batched generations equal their unbatched counterparts. Right padding would instead require gathering each row's last real position and inserting new tokens at different columns, which is why generation APIs left-pad.

</details>

**Exercise 16.14 ★★★ — A grouped-query attention module.** Write a `GQAttention(d, n_head, n_kv_head)` module with separate `q` and `kv` projections. (a) Count its parameters against MHA for $d=512$, 8 query heads and 2 kv heads. (b) Show that when the kv projections of an MHA layer are constructed by copying one kv head per group, the GQA and MHA layers give identical outputs.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

class GQAttention(nn.Module):
    def __init__(self, d, n_head, n_kv_head):
        super().__init__()
        assert n_head % n_kv_head == 0
        self.h, self.hkv, self.dh = n_head, n_kv_head, d // n_head
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * n_kv_head * self.dh, bias=False)
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.hkv, self.dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

d, H, Hkv = 512, 8, 2
gqa, mha = GQAttention(d, H, Hkv), GQAttention(d, H, H)
count = lambda m: sum(p.numel() for p in m.parameters())
print("params MHA", count(mha), "GQA", count(gqa), f"ratio {count(gqa) / count(mha):.3f}")

# Build an MHA layer whose kv heads are copies: head j of MHA uses kv head j // (H // Hkv)
dh = d // H
with torch.no_grad():
    mha.q.weight.copy_(gqa.q.weight); mha.o.weight.copy_(gqa.o.weight)
    Wk, Wv = gqa.kv.weight.view(2, Hkv, dh, d)
    rep = lambda W: W.repeat_interleave(H // Hkv, dim=0).reshape(H * dh, d)
    mha.kv.weight.copy_(torch.cat([rep(Wk), rep(Wv)], dim=0))
x = torch.randn(2, 12, d)
print("max |GQA - MHA(copied kv)| =", (gqa(x) - mha(x)).abs().max().item())
```

Line by line: the kv projection outputs $2\,n_{\text{kv}}d_h$ features instead of $2d$; the `view(B, T, 2, hkv, dh).permute(2, 0, 3, 1, 4)` splits keys from values and moves heads before time. For $d=512$ the MHA layer has $4d^2=1{,}048{,}576$ weights and the GQA layer $2d^2+2\cdot 2\cdot 64\cdot 512 = 655{,}360$ (ratio 0.625), and its KV cache is 4× smaller. In part (b), repeating each kv head's projection rows `H // Hkv` times with `repeat_interleave` reproduces exactly what `enable_gqa=True` does internally, so the outputs agree exactly (the difference printed is 0.0, because the same numbers flow through the same kernels). This is also how GQA checkpoints are converted ("up-trained") from MHA ones in reverse, by mean-pooling kv heads within each group.

</details>

**Exercise 16.15 ★★★ — Temperature is not a sequence-level temperature.** Sampling token by token from $\mathrm{softmax}(\mathbf z_t/\tau)$ is often described as sampling sequences from $p(\mathbf x)^{1/\tau}$, renormalized. Show with an exact two-step example that this is false, and explain why.

<details markdown="1"><summary>Solution</summary>

```python
import itertools, torch
p1 = torch.tensor([0.6, 0.4])                      # p(x1)
p2 = torch.tensor([[0.5, 0.5],                     # p(x2 | x1=0): uncertain
                   [0.99, 0.01]])                  # p(x2 | x1=1): confident
tau = 0.5
def temper(p):
    w = p ** (1 / tau)
    return w / w.sum(-1, keepdim=True)
local = {(a, b): (temper(p1)[a] * temper(p2[a])[b]).item() for a, b in itertools.product([0, 1], repeat=2)}
joint = {(a, b): (p1[a] * p2[a, b]).item() for a, b in local}
Z = sum(v ** (1 / tau) for v in joint.values())
glob = {k: v ** (1 / tau) / Z for k, v in joint.items()}
for k in local:
    print(k, f"token-level {local[k]:.4f}   sequence-level {glob[k]:.4f}")
```

Line by line: the model is fully specified by $p(x_1)$ and $p(x_2\mid x_1)$. Token-level tempering sharpens each conditional separately; sequence-level tempering sharpens the joint $p(x_1,x_2)$ and renormalizes globally. They disagree: token-level gives $(0,0)$ and $(0,1)$ 0.3462 each and $(1,0)$ 0.3077, while sequence-level gives 0.2672, 0.2672 and 0.4656. The reason is that tempering a conditional renormalizes it locally: after $x_1=0$ the model is uncertain, and tempering cannot make $(0,\cdot)$ sequences less likely as a group, while globally the confident branch $x_1=1,x_2=0$ (joint probability 0.396) should win. Exact sequence-level tempering would require the normalizer of every prefix, which is intractable for real LMs; this is one reason "low-temperature" sampling and beam search behave differently.

</details>

---
## 16.14 Projects

!!! example "Project 16.1 — A scaling study on your own corpus"
    Assemble a few megabytes of public-domain or self-written text you have locally (no tokenizer or model downloads). Train a byte-level BPE tokenizer with 2k–8k merges and a family of GPTs with 4–6 sizes spanning at least a factor of 30 in non-embedding parameters, each for a fixed token budget. Plot validation bits per byte against parameters on log–log axes and fit $L(N)=L_\infty + A N^{-\alpha}$. Then fix compute $C=6ND$ and vary the split between $N$ and $D$: where is your compute-optimal point, and how many tokens per parameter does it use? Report error bars from 3 seeds and discuss how the fitted irreducible loss $L_\infty$ compares with a compression baseline (for example `gzip` or `xz` bits per byte on the same validation text).

!!! example "Project 16.2 — A chemical language model (science)"
    Write a generator of valid molecules as strings (for instance, linear alkanes, alcohols and simple rings in a SMILES-like grammar you define, with valence rules you can check in Python). Train a character GPT on 50k generated strings. Measure **validity** (fraction of samples that parse under your grammar), **uniqueness** and **novelty** (fraction not in the training set) as a function of sampling temperature and top-$p$. Then fine-tune toward a property (for example molecular weight in a range) by re-weighting training data or by a simple REINFORCE objective ([Chapter 22](22-reinforcement-learning.md)), and report the trade-off between property score and diversity.

!!! example "Project 16.3 — Variational autoregressive networks for the 2D Ising model (science)"
    Extend Worked Example 16.3 to an $L\times L$ Ising model ($L=8$–16) in raster order. Instead of learning from samples, train by **minimizing the variational free energy** $F_q=\mathbb E_{q}[E(\mathbf s)+T\log q(\mathbf s)]$ with the score-function gradient $\nabla F_q=\mathbb E_q[(E+T\log q - b)\nabla\log q]$ with a baseline $b$ (Wu, Wang and Zhang, 2019). Compare $F_q$ with the exact Onsager free energy in the thermodynamic limit, and with exact enumeration for $L=4$. Measure energy and magnetization against Monte Carlo across the critical temperature $T_c=2/\ln(1+\sqrt2)$, and diagnose mode collapse (all-up versus all-down) at low temperature; fix it with $\mathbb Z_2$ symmetrization $q_{\text{sym}}(\mathbf s)=\tfrac12[q(\mathbf s)+q(-\mathbf s)]$.

!!! example "Project 16.4 — A mini inference engine"
    Build a serving loop for your GPT with: a KV cache preallocated as one tensor of shape `(L, 2, B_max, H, T_max, d_h)`; **continuous batching** (requests join and leave the batch at every step, each with its own position); a **paged** cache variant with fixed-size blocks and a block table per request; and **speculative decoding** with a 1-layer draft model, verified in one chunked forward pass of the target model with the bottom-right causal mask. Prove with tests that every optimization leaves greedy outputs unchanged, then measure tokens/s and memory against the naive loop for 1, 8 and 32 concurrent requests.

---

## 16.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Long contexts at sub-quadratic cost without losing recall | State-space models and linear attention (Mamba, RWKV, gated linear attention), hybrid attention/SSM stacks, sparse and sliding-window attention with retrieval, KV-cache compression and eviction | NeurIPS, ICML, ICLR, COLM |
| Tokenization is a fixed, lossy pre-processing step that causes artifacts | Byte-level models with learned patching (MegaByte, Byte Latent Transformer), multilingual-fair tokenizers, tokenizer transfer between pretrained models | ACL, EMNLP, ICLR, NeurIPS |
| Running out of high-quality text | Scaling laws for repeated and synthetic data, data selection and deduplication, curriculum and mixture optimization, distillation from larger models | NeurIPS, ICML, TMLR, COLM |
| Faster decoding than one forward pass per token | Speculative and multi-token prediction, parallel and diffusion-style LMs, early-exit layers, quantized and sparse inference kernels | MLSys, ICML, NeurIPS, OSDI |
| Language models of scientific sequences that respect physics and chemistry | Protein, DNA, crystal-structure and SMILES LMs with symmetry-aware tokenizations, property-conditioned generation, autoregressive models as variational ansätze for many-body physics | Nature Machine Intelligence, Phys. Rev. Lett., Phys. Rev. B, NeurIPS (AI4Science), J. Chem. Theory Comput. |

---

## 16.16 Summary

- An autoregressive LM factorizes $p(x_{1:T})=\prod_t p(x_t\mid x_{<t})$ exactly; training minimizes per-token cross-entropy, which is bounded below by the entropy rate of the data. A fresh model should start at $\ln V$.
- Perplexity is $e^{\text{loss}}$ and is only comparable within one tokenizer; compare models with bits per byte (or per character).
- Byte-level BPE learns merges of frequent adjacent pairs, has no unknown tokens, shortens sequences, and leaves visible artifacts in model behavior. Encode by merge rank.
- Training data are windows with targets shifted by one; split train and validation by position or document; mask padding with `ignore_index=-100`.
- A GPT is token + position embeddings, $L$ pre-norm blocks of causal MHA and MLP, a final LayerNorm and a (usually tied) output head, with about $12Ld^2$ non-embedding parameters and GPT-2 initialization.
- Train with AdamW (decay only matrices), $\beta_2=0.95$, warmup + cosine, gradient clipping, and evaluation in `eval()` mode averaged over batches.
- Decoding reshapes the next-token distribution: temperature, top-$k$, top-$p$, min-$p$, repetition penalty; greedy and beam search maximize probability but produce repetitive text.
- A KV cache makes decoding exact and linear per token; chunked queries need a bottom-right causal mask (`is_causal=True` is top-left aligned). Cache memory is $2LTn_{\text{kv}}d_h$ elements per sequence; MQA/GQA shrink it.
- Planning numbers: $C\approx6ND$ for training, $2N$ per generated token, $D\approx20N$ for compute-optimal training, 16 bytes per parameter for Adam in mixed precision; build models on the `meta` device to count parameters for free.

**Quiz:** [100 questions on this chapter](../quizzes/16-language-models-quiz.md)

**Further reading:**

- PyTorch documentation: `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.Embedding`, `torch.nn.functional.cross_entropy`, `torch.optim.AdamW`, `torch.optim.lr_scheduler`, and the "Meta device" notes ([https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)).
- C. E. Shannon, "Prediction and entropy of printed English" (1951).
- Y. Bengio, R. Ducharme, P. Vincent, C. Jauvin, "A neural probabilistic language model" (2003).
- R. Sennrich, B. Haddow, A. Birch, "Neural machine translation of rare words with subword units" (2016).
- A. Vaswani et al., "Attention is all you need" (2017).
- A. Radford, K. Narasimhan, T. Salimans, I. Sutskever, "Improving language understanding by generative pre-training" (2018); A. Radford et al., "Language models are unsupervised multitask learners" (2019).
- O. Press, L. Wolf, "Using the output embedding to improve language models" (2017).
- N. Shazeer, "Fast transformer decoding: one write-head is all you need" (2019); J. Ainslie et al., "GQA: training generalized multi-query transformer models from multi-head checkpoints" (2023).
- A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi, "The curious case of neural text degeneration" (2020).
- N. S. Keskar et al., "CTRL: a conditional transformer language model for controllable generation" (2019).
- J. Kaplan et al., "Scaling laws for neural language models" (2020); J. Hoffmann et al., "Training compute-optimal large language models" (2022).
- W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (2023); Y. Leviathan, M. Kalman, Y. Matias, "Fast inference from transformers via speculative decoding" (2023).
- D. Wu, L. Wang, P. Zhang, "Solving statistical mechanics using variational autoregressive networks", Phys. Rev. Lett. 122, 080602 (2019).
