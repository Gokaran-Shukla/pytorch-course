# Chapter 16 quiz — Language modelling

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions grouped by the concepts of [Chapter 16](../chapters/16-language-models.md). "Single" questions have exactly one correct option; "multiple" questions have one or more, and you must select all of them. Try each question before opening the explanation, write down your answer, and score yourself at the end. Code in questions is meant to be reasoned about; every output quoted in the explanations was produced by PyTorch 2.x on CPU.

## Part A — The language modelling objective and its metrics (Q1–Q10)

**Q1 (single).** Which statement about the factorization $p(x_{1:T})=\prod_t p(x_t\mid x_{<t})$ is correct?

- (A) It is an approximation that becomes exact only for Markov sources.
- (B) It is an exact identity of probability (the chain rule) for any joint distribution.
- (C) It holds only if tokens are independent.
- (D) It requires the vocabulary to be finite.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no Markov assumption is needed; *truncating* the conditioning set (as $n$-gram models do) is the approximation.
- (B) Right: the chain rule holds for every joint distribution and every ordering of variables.
- (C) Wrong: independence would reduce each factor to $p(x_t)$; the chain rule is general.
- (D) Wrong: the chain rule also holds for continuous variables (with densities); finiteness is only needed for a softmax output.

</details>

**Q2 (single).** What does this print?

```python
# no-check
import torch, torch.nn.functional as F
print(F.cross_entropy(torch.zeros(4, 10), torch.tensor([1, 2, 3, 4])))
```

- (A) `tensor(0.)`
- (B) `tensor(2.3026)`
- (C) `tensor(10.)`
- (D) `tensor(0.1000)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: zero logits give a uniform distribution, not a perfect prediction.
- (B) Right: uniform over 10 classes gives $-\log(1/10)=\ln 10=2.3026$ for every row, and the mean is the same.
- (C) Wrong: that would be the perplexity $e^{2.3026}=10$, not the loss.
- (D) Wrong: 0.1 is the probability assigned to the target, not the loss.

</details>

**Q3 (single).** A model's validation loss is 1.0 nats per token. What is its perplexity?

- (A) 1.0
- (B) 2.0
- (C) $e\approx 2.718$
- (D) 10.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: perplexity 1 corresponds to loss 0 (certainty).
- (B) Wrong: that would be $2^{1}$, the perplexity if the loss were 1 *bit*.
- (C) Right: perplexity $=e^{\mathcal L}$ when the loss is in nats.
- (D) Wrong: no base-10 logarithm is involved.

</details>

**Q4 (multiple — select all that apply).** Which statements about the expected cross-entropy $\mathbb E_p[-\log p_\theta]$ are true?

- (A) It equals $H(p)+D_{\mathrm{KL}}(p\|p_\theta)$.
- (B) It can be made smaller than the entropy rate of the data by training longer.
- (C) It is minimized exactly when $p_\theta=p$.
- (D) The entropy term is the "irreducible loss" in scaling laws.
- (E) It is symmetric in $p$ and $p_\theta$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: add and subtract $\mathbb E_p[\log p]$ to split cross-entropy into entropy plus KL.
- (B) Wrong: KL is non-negative, so the expected loss is at least $H(p)$ (a training-set loss can go lower by overfitting, but not the expected loss).
- (C) Right: KL vanishes only when the two distributions agree.
- (D) Right: the term that does not depend on the model is the irreducible part.
- (E) Wrong: cross-entropy and KL are asymmetric.

</details>

**Q5 (single).** A freshly initialized LM with $V=50{,}257$ reports an initial loss of 10.8. What should you conclude?

- (A) Initialization is fine: $\ln 50257\approx 10.8$.
- (B) The model is overconfident: the loss should be near 1.
- (C) The learning rate is too high.
- (D) The causal mask is missing.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: a near-uniform initial prediction gives $\ln V=\ln 50257\approx 10.82$, exactly what a good initialization should produce.
- (B) Wrong: no untrained model should reach 1 nat; the reference point is $\ln V$.
- (C) Wrong: the loss before the first update does not depend on the learning rate.
- (D) Wrong: a missing mask shows up during training (loss collapses suspiciously), not in the initial value.

</details>

**Q6 (multiple — select all that apply).** Two models are evaluated on the same English text: model 1 uses characters (perplexity 2.9 per character), model 2 uses BPE with 4.1 characters per token on average (perplexity 60 per token). Which statements are true?

- (A) Model 1 is better because 2.9 < 60.
- (B) Model 1 uses $\log_2 2.9\approx1.54$ bits per character.
- (C) Model 2 uses $\log_2 60/4.1\approx1.44$ bits per character.
- (D) Model 2 compresses the text better.
- (E) Perplexities with different tokenizers can be compared directly if the text is the same.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D.**

- (A) Wrong: the perplexities are per different units.
- (B) Right: $\log_2 2.9=1.536$.
- (C) Right: $\log_2 60=5.907$ bits per token, divided by 4.1 characters per token is 1.441 bits per character.
- (D) Right: 1.44 < 1.54 bits per character.
- (E) Wrong: identical text is necessary but not sufficient; the normalization unit must also match.

</details>

**Q7 (multiple — select all that apply).** Why do LM implementations work with sums of log-probabilities rather than products of probabilities?

- (A) The product of thousands of probabilities underflows to zero in floating point.
- (B) Sums of logs stay in a well-scaled range and can be accumulated stably.
- (C) Products are not differentiable.
- (D) The per-token loss $-\log p$ adds up over tokens, so the total loss of a text is a sum.
- (E) PyTorch has no product reduction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: a probability like $e^{-200}$ is far below the smallest positive float32 (about $1.4\times10^{-45}$), so it becomes 0.
- (B) Right: log-probabilities of a long text are ordinary numbers in the hundreds or thousands.
- (C) Wrong: products are differentiable; the problem is numerical range.
- (D) Right: $-\log\prod_t p_t=\sum_t(-\log p_t)$, which is why the loss is a sum (or mean) over tokens.
- (E) Wrong: `torch.prod` exists.

</details>

**Q8 (multiple — select all that apply).** In Chapter 16's synthetic grammar the exact entropy floor was 0.198 nats/char while the trained GPT reached about 0.32. Which explanations are valid?

- (A) Windows of 32 characters often start mid-sentence, so early positions are predicted with little context.
- (B) The model was trained for only 300 steps.
- (C) The entropy floor assumes unlimited context.
- (D) The floor is wrong because the GPT reached a lower loss on some batches.
- (E) A loss above the floor proves overfitting.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: predictions near the start of a window lack the context needed to know the word.
- (B) Right: the run is far from converged; the loss was still falling.
- (C) Right: the entropy rate is a limit for predictions conditioned on the full past.
- (D) Wrong: individual batches fluctuate; the floor applies to the expectation.
- (E) Wrong: overfitting shows as a train/validation gap; here they track each other.

</details>

**Q9 (single).** An $n$-gram count model of increasing order on the chapter's corpus gave validation losses 0.2055 (order 6), 0.2036 (order 8), 0.2100 (order 12), 0.2595 (order 16). Why does the loss rise for large orders?

- (A) Longer contexts contain less information.
- (B) The number of distinct contexts explodes, each is seen rarely, and the smoothed estimates become high-variance.
- (C) Add-$\alpha$ smoothing is only defined for bigrams.
- (D) The validation text is shorter than 16 characters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: conditioning on more never removes information from the true distribution; the problem is estimation.
- (B) Right: this is variance from data sparsity (4,708 distinct contexts at order 16).
- (C) Wrong: add-$\alpha$ smoothing applies to any context table.
- (D) Wrong: the validation text has thousands of characters.

</details>

**Q10 (multiple — select all that apply).** Which quantities are tokenizer-independent ways to compare LMs on the same text?

- (A) Total negative log-likelihood of the whole text in bits.
- (B) Bits per UTF-8 byte.
- (C) Perplexity per token.
- (D) Bits per character for a fixed character encoding.
- (E) Loss per token in nats.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the total code length of the same text is comparable across tokenizations.
- (B) Right: dividing total bits by a fixed property of the text (its byte count) keeps comparability.
- (C) Wrong: tokens differ between tokenizers.
- (D) Right: characters are a fixed unit for a given text.
- (E) Wrong: per-token losses depend on token granularity.

</details>

## Part B — Character tokenization (Q11–Q17)

**Q11 (single).** What happens here?

```python
# no-check
import torch, torch.nn as nn
emb = nn.Embedding(5, 3)
emb(torch.tensor([1.0]))
```

- (A) It returns row 1 of the embedding.
- (B) It raises a `RuntimeError` because indices must be an integer type.
- (C) It interpolates between rows 1 and 2.
- (D) It returns a zero vector.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: floats are not silently cast to indices.
- (B) Right: PyTorch raises "Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int".
- (C) Wrong: embeddings are lookups, not interpolations.
- (D) Wrong: there is no fallback value.

</details>

**Q12 (single).** A character tokenizer was built on lowercase text. What does `nn.Embedding(V, d)` do when given an index equal to `V`?

- (A) Returns the last row.
- (B) Raises `IndexError: index out of range in self`.
- (C) Wraps around to row 0.
- (D) Returns NaN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no clamping happens.
- (B) Right: valid indices are $0,\dots,V-1$; on CPU you get this `IndexError` (on GPU, a device-side assertion).
- (C) Wrong: there is no modular indexing.
- (D) Wrong: it errors instead.

</details>

**Q13 (multiple — select all that apply).** What are reasons to reserve special tokens like `<bos>`, `<eos>` and `<pad>`?

- (A) `<eos>` lets the model learn when to stop generating.
- (B) `<pad>` fills batches of unequal lengths.
- (C) `<bos>` gives the first real token a context to be predicted from.
- (D) They make the vocabulary smaller.
- (E) They remove the need for a causal mask.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: generation stops when `<eos>` is sampled.
- (B) Right: padding makes rectangular tensors; it must then be masked.
- (C) Right: with `<bos>` the model predicts $x_1$ from $(\texttt{<bos>})$, so the first token also gets a training signal.
- (D) Wrong: they add entries.
- (E) Wrong: special tokens have nothing to do with causality.

</details>

**Q14 (single).** With an `<unk>` token, the chapter's tokenizer encoded "thé" and decoded `'th<unk>'`. Which risk does this create in evaluation?

- (A) None, because `<unk>` is never predicted.
- (B) Unseen characters collapse into one easy-to-predict symbol, which can make the reported loss unfairly low and the round trip lossy.
- (C) The loss becomes infinite.
- (D) The model can no longer be trained.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `<unk>` is a target like any other.
- (B) Right: many different rare characters map to the same id, so the model only has to predict "something rare", and `decode(encode(s)) != s`.
- (C) Wrong: the probability of `<unk>` is finite.
- (D) Wrong: training proceeds; the issue is information loss.

</details>

**Q15 (single).** What does `torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)` return for three 1-D tensors of lengths 4, 9 and 6?

- (A) A tensor of shape `(9, 3)`.
- (B) A tensor of shape `(3, 9)` with zeros after each sequence's end.
- (C) A list of three tensors of length 9.
- (D) A tensor of shape `(3, 19)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the shape with the default `batch_first=False`.
- (B) Right: sequences are right-padded to the longest length with the padding value.
- (C) Wrong: it returns one stacked tensor.
- (D) Wrong: sequences are not concatenated.

</details>

**Q16 (multiple — select all that apply).** Which dtypes can index `nn.Embedding` without error?

- (A) `torch.long`
- (B) `torch.int32`
- (C) `torch.float32`
- (D) `torch.bool`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: `int64` is the standard index type.
- (B) Right: the error message lists "Long, Int" as accepted types.
- (C) Wrong: floats raise a `RuntimeError`.
- (D) Wrong: booleans are not accepted as embedding indices.

</details>

**Q17 (single).** For training, what should the target be at a padded position?

- (A) The `<pad>` id, so the model learns to output padding.
- (B) `-100` (the default `ignore_index`), so it contributes neither loss nor gradient.
- (C) A random token id.
- (D) The `<eos>` id.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: training on padding wastes capacity and biases the model toward `<pad>`.
- (B) Right: ignored targets are removed from both the sum and the averaging denominator.
- (C) Wrong: random targets add noise.
- (D) Wrong: `<eos>` belongs only at the real end of a sequence.

</details>

## Part C — Byte-pair encoding (Q18–Q29)

**Q18 (single).** What is the core step of BPE training?

- (A) Split the most frequent word into characters.
- (B) Repeatedly merge the most frequent adjacent pair of symbols into a new symbol.
- (C) Cluster character embeddings with $k$-means.
- (D) Remove the least frequent characters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: BPE starts from characters or bytes and builds up.
- (B) Right: each merge adds one vocabulary entry.
- (C) Wrong: BPE is a counting algorithm, not clustering.
- (D) Wrong: that is pruning, not BPE (the Unigram method prunes, but differently).

</details>

**Q19 (multiple — select all that apply).** Which are advantages of **byte-level** BPE over character-level BPE with an `<unk>` token?

- (A) Every string is representable, so no `<unk>` is ever needed.
- (B) The base vocabulary is fixed at 256 symbols.
- (C) Each token always decodes to valid UTF-8 on its own.
- (D) Non-ASCII text such as "café" round-trips exactly.
- (E) Sequences are always shorter than with characters.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: any UTF-8 string is a sequence of bytes.
- (B) Right: there are 256 byte values.
- (C) Wrong: a token can hold part of a multi-byte character (Exercise 16.6), so per-token decoding can fail.
- (D) Right: the chapter's round trip of "naïve café" printed `True`.
- (E) Wrong: for unseen scripts, byte-level sequences can be *longer* than characters (each Chinese character is 3 bytes).

</details>

**Q20 (single).** How many UTF-8 bytes do "é", "⚛" and "😀" take, respectively?

- (A) 1, 1, 1
- (B) 2, 3, 4
- (C) 2, 2, 2
- (D) 1, 2, 3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: only ASCII fits in one byte.
- (B) Right: `len('é'.encode())` is 2, `'⚛'` is 3 (U+269B), `'😀'` is 4 (outside the Basic Multilingual Plane).
- (C) Wrong: UTF-8 is variable-length.
- (D) Wrong: "é" (U+00E9) already needs 2 bytes.

</details>

**Q21 (single).** Why does a BPE trainer pre-tokenize text (for example into words with their leading space) before counting pairs?

- (A) To make merges cross word boundaries more often.
- (B) To prevent merges across chunk boundaries and to count each distinct chunk once with its frequency, which is faster.
- (C) To lowercase the text.
- (D) Because BPE cannot handle spaces.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is the opposite.
- (B) Right: merges like "e t" spanning "the tree" are blocked, and counting over the word-frequency table is much cheaper than over the raw stream.
- (C) Wrong: pre-tokenization does not change case.
- (D) Wrong: spaces are ordinary bytes; GPT-2 attaches them to the following word.

</details>

**Q22 (multiple — select all that apply).** When encoding new text with a trained BPE, which statements are correct?

- (A) Merges should be applied in the order they were learned (by rank).
- (B) Greedy longest-match encoding always gives the same segmentation as rank order.
- (C) Applying merges by rank reproduces the segmentation style the model saw during training.
- (D) Unknown byte pairs are left as separate tokens.
- (E) The encoder must re-run BPE training on the new text.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: the lowest-rank available pair is merged first.
- (B) Wrong: longest-match can produce a different, unseen segmentation.
- (C) Right: this is why rank order matters.
- (D) Right: pairs with no learned merge stay as their individual tokens.
- (E) Wrong: encoding only applies the fixed merge table.

</details>

**Q23 (single).** In the chapter's BPE run with 40 merges, the 483-byte paragraph became 274 tokens. What is the compression?

- (A) 0.57 bytes/token
- (B) 1.76 bytes/token
- (C) 2.74 bytes/token
- (D) 40 bytes/token

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is tokens per byte (274/483).
- (B) Right: 483/274 = 1.76.
- (C) Wrong: not derived from these numbers.
- (D) Wrong: the number of merges is unrelated to the ratio.

</details>

**Q24 (single).** Why must the BPE trainer break ties between equally frequent pairs deterministically?

- (A) Python's `max` raises on ties.
- (B) Otherwise two training runs (or two implementations) can produce different merge tables and incompatible tokenizers.
- (C) Ties make BPE non-terminating.
- (D) Ties are impossible in natural text.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `max` returns the first maximal element; it does not raise.
- (B) Right: the first maximal element depends on dictionary iteration order, which depends on insertion order, so explicit tie-breaking makes the result reproducible.
- (C) Wrong: each merge still reduces pairs; the loop terminates.
- (D) Wrong: ties are common, especially late in training.

</details>

**Q25 (multiple — select all that apply).** Which LM behaviors can be caused by tokenization?

- (A) Difficulty counting letters in a word that is a single token.
- (B) Inconsistent arithmetic because numbers are split into irregular chunks.
- (C) Different outputs for prompts ending with or without a trailing space.
- (D) The vanishing gradient problem in deep networks.
- (E) Worse performance on languages under-represented in the tokenizer's training data.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the model sees one id, not letters.
- (B) Right: "1234" and "1235" may be chunked differently.
- (C) Right: a trailing space changes which tokens appear.
- (D) Wrong: vanishing gradients are an optimization issue unrelated to tokens.
- (E) Right: such text is split into many short tokens, shortening the effective context and wasting capacity.

</details>

**Q26 (multiple — select all that apply).** What does increasing the vocabulary size $V$ do, other things equal?

- (A) Shortens token sequences for the same text.
- (B) Enlarges the embedding and output matrices.
- (C) Spreads the training data over more, rarer tokens.
- (D) Lowers the initial loss of a freshly initialized model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: more merges mean longer tokens.
- (B) Right: they have $Vd$ parameters each (one matrix if tied).
- (C) Right: each extra token is seen less often.
- (D) Wrong: the initial loss $\ln V$ grows with $V$.

</details>

**Q27 (single).** The chapter's BPE trainer recounts all pairs after every merge. What is its complexity, and how do production trainers improve it?

- (A) $O(M)$; nothing to improve.
- (B) $O(M\cdot N)$ for $M$ merges over $N$ symbols; they update pair counts incrementally with a priority queue.
- (C) $O(N\log N)$; they use GPUs.
- (D) $O(2^N)$; they use dynamic programming.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: every merge scans the data.
- (B) Right: incremental updates touch only the pairs affected by each merge.
- (C) Wrong: the naive algorithm is not $N\log N$; GPUs are not the fix.
- (D) Wrong: BPE is not exponential.

</details>

**Q28 (multiple — select all that apply).** A model generates byte-level tokens and streams them to a user one at a time. Which are correct?

- (A) Decoding each token separately with `errors="replace"` may print replacement characters.
- (B) An incremental UTF-8 decoder buffers incomplete byte sequences.
- (C) The problem cannot occur for tokens that are complete ASCII words.
- (D) The fix is to retrain the tokenizer without byte fallback.
- (E) `codecs.getincrementaldecoder("utf-8")` returns empty strings until a character is complete.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the naive decode in Exercise 16.6 printed "na��ve".
- (B) Right: that is its purpose.
- (C) Right: ASCII bytes are complete characters by themselves.
- (D) Wrong: the decoding side solves this; byte fallback is valuable.
- (E) Right: it returned 4 empty pieces in the exercise.

</details>

**Q29 (single).** A byte-level BPE tokenizer was trained on English only. How is the Japanese word "日本" (6 UTF-8 bytes) most likely encoded?

- (A) As `<unk>`.
- (B) As about 6 tokens (individual bytes or short byte pairs).
- (C) As one token.
- (D) It raises an encoding error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: byte-level tokenizers have no `<unk>`.
- (B) Right: with no learned merges for these bytes it falls back to (nearly) one token per byte.
- (C) Wrong: no merge for this word was learned.
- (D) Wrong: any byte sequence is encodable.

</details>

## Part D — From a token stream to training examples (Q30–Q37)

**Q30 (single).** For a window $w_0,\dots,w_T$ of $T+1$ tokens, what are the input and target?

- (A) $x=w_{1:T}$, $y=w_{0:T-1}$
- (B) $x=w_{0:T-1}$, $y=w_{1:T}$
- (C) $x=y=w_{0:T-1}$
- (D) $x=w_{0:T}$, $y=w_T$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: this would predict the past from the future.
- (B) Right: each input position predicts the next token.
- (C) Wrong: copying the input as target teaches the identity (and with tied weights is trivially easy, Exercise 16.4).
- (D) Wrong: that gives only one prediction per window instead of $T$.

</details>

**Q31 (single).** A causal LM processes a batch of $B=16$ windows of length $T=256$. How many next-token predictions contribute to the loss (no padding)?

- (A) 16
- (B) 256
- (C) 4,096
- (D) 65,536

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that counts one prediction per window.
- (B) Wrong: that counts one window.
- (C) Right: $16\times256=4096$ predictions from one forward pass.
- (D) Wrong: that is $256^2$, the size of one attention matrix.

</details>

**Q32 (multiple — select all that apply).** Which splitting strategies avoid leaking validation text into training?

- (A) First 90% of the stream for training, last 10% for validation.
- (B) Random windows assigned to train or validation by coin flip.
- (C) Splitting by document, then building windows within each split.
- (D) Deduplicating near-identical documents across splits.
- (E) Using the same windows for both but with different random seeds.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: a positional split keeps the two parts disjoint (up to one window at the boundary).
- (B) Wrong: overlapping windows share text across splits.
- (C) Right: documents never span both splits.
- (D) Right: near-duplicates would otherwise leak content.
- (E) Wrong: identical data in both splits measures memorization.

</details>

**Q33 (single).** What does this print?

```python
# no-check
import torch, torch.nn.functional as F
print(F.cross_entropy(torch.randn(2, 3), torch.tensor([-100, -100])))
```

- (A) `tensor(0.)`
- (B) `tensor(nan)`
- (C) It raises an error.
- (D) The mean of the logits.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: PyTorch does not special-case an empty set of targets.
- (B) Right: with every target ignored, the mean is $0/0$, which is NaN. A micro-batch made only of padding can therefore poison training; guard against it.
- (C) Wrong: no error is raised.
- (D) Wrong: logits are never averaged directly.

</details>

**Q34 (multiple — select all that apply).** With `reduction="mean"` and `ignore_index=-100`, which are true?

- (A) The denominator is the number of non-ignored targets.
- (B) Averaging per-micro-batch means is equal to the global token mean when micro-batches have different numbers of real tokens.
- (C) Large-scale trainers often sum token losses and divide by the global token count.
- (D) Ignored positions receive zero gradient.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: the chapter's example averaged over 8, not 10.
- (B) Wrong: a mean of means weights small micro-batches too heavily.
- (C) Right: that keeps every token equally weighted.
- (D) Right: they are excluded from the loss entirely.

</details>

**Q35 (single).** You pack many documents into one long stream separated by `<eos>`. With plain causal attention, what happens at document boundaries?

- (A) Tokens of a new document can attend to the end of the previous document in the same window.
- (B) Attention automatically resets at `<eos>`.
- (C) The model cannot be trained.
- (D) Loss at the boundary is ignored automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the causal mask only enforces order; a block-diagonal document mask is needed to stop cross-document attention.
- (B) Wrong: `<eos>` is an ordinary token for attention.
- (C) Wrong: packing is standard and works well.
- (D) Wrong: nothing is ignored unless you set it.

</details>

**Q36 (single).** A dataset draws random offsets with NumPy's global RNG inside `__getitem__`, and the DataLoader uses 4 workers. What is the classic failure?

- (A) The DataLoader crashes.
- (B) Workers may inherit identical NumPy RNG states and produce duplicate windows.
- (C) Offsets are always zero.
- (D) Batches come out of order.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no error occurs, which is why the bug is silent.
- (B) Right: PyTorch seeds its own generator per worker, but not NumPy's global state in every setup; seed it in `worker_init_fn` or use `torch` random functions.
- (C) Wrong: offsets are random, just duplicated across workers.
- (D) Wrong: ordering is unrelated.

</details>

**Q37 (multiple — select all that apply).** Which statements about random windows versus sequential chunks are correct?

- (A) Random windows give different alignments each epoch.
- (B) Sequential non-overlapping chunks are simple for single passes over huge data.
- (C) Random windows require padding.
- (D) Both produce $T$ predictions per window.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: offsets are resampled.
- (B) Right: that is the usual large-scale pipeline.
- (C) Wrong: all windows have the same length.
- (D) Right: the shift-by-one structure is the same.

</details>

## Part E — Embeddings as lookup tables and cross-entropy layouts (Q38–Q44)

**Q38 (single).** What is `nn.Embedding(V, V)` mathematically, as a bigram LM?

- (A) A convolution over tokens.
- (B) A $V\times V$ table whose row $a$ holds the logits of the next token after $a$; equivalent to one-hot times a matrix.
- (C) A recurrent network.
- (D) A softmax over the vocabulary.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: there is no sliding filter.
- (B) Right: lookup equals one-hot multiplication without building the one-hot vector.
- (C) Wrong: no state is carried.
- (D) Wrong: the softmax is applied afterwards in the loss.

</details>

**Q39 (single).** Trained to convergence by maximum likelihood without weight decay, what does the neural bigram reach?

- (A) The add-one smoothed bigram.
- (B) The unsmoothed count bigram (maximum-likelihood estimate).
- (C) The unigram distribution.
- (D) The uniform distribution.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: smoothing requires a prior (weight decay acts somewhat like one).
- (B) Right: the chapter's run approached the count-bigram optimum 1.8989 from above.
- (C) Wrong: the model conditions on the previous token.
- (D) Wrong: it learns the data's statistics.

</details>

**Q40 (single).** What does this raise?

```python
# no-check
import torch, torch.nn.functional as F
logits = torch.randn(2, 5, 7)            # (B, T, V)
targets = torch.randint(5, (2, 5))       # (B, T)
F.cross_entropy(logits, targets)
```

- (A) Nothing; it works.
- (B) `RuntimeError: Expected target size [2, 7], got [2, 5]`
- (C) `IndexError`
- (D) `TypeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: for 3-D input, dimension 1 is the class dimension, so PyTorch expects targets of shape `(2, 7)`.
- (B) Right: this is the exact message.
- (C) Wrong: it is a shape check, not an index error.
- (D) Wrong: the types are fine.

</details>

**Q41 (multiple — select all that apply).** Which calls compute the correct per-token LM loss for logits `(B, T, V)` and targets `(B, T)`?

- (A) `F.cross_entropy(logits.view(-1, V), targets.view(-1))`
- (B) `F.cross_entropy(logits.transpose(1, 2), targets)`
- (C) `F.cross_entropy(logits, targets)`
- (D) `F.cross_entropy(logits.flatten(0, 1), targets.flatten())`
- (E) `F.cross_entropy(logits.permute(0, 2, 1), targets)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: flatten to `(B*T, V)`; `view` works on a contiguous tensor.
- (B) Right: `(B, V, T)` puts classes second, as required.
- (C) Wrong: classes would be read from dimension 1, which is time.
- (D) Right: same as (A), and `flatten` also works on non-contiguous tensors.
- (E) Right: equivalent to (B).

</details>

**Q42 (single).** Why is the case $T=V$ especially dangerous for the layout bug above?

- (A) Because it raises a confusing error.
- (B) Because shapes then match and the wrong call runs silently, treating time as classes.
- (C) Because it doubles memory.
- (D) It is not dangerous.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the danger is the absence of an error.
- (B) Right: a silent wrong loss is the worst kind of bug.
- (C) Wrong: memory is unchanged.
- (D) Wrong: see (B).

</details>

**Q43 (multiple — select all that apply).** The chapter trained the bigram table with `-(counts * log_softmax(W)).sum() / N`. Which are true?

- (A) It equals the token-level mean cross-entropy over the training stream.
- (B) It is cheaper because it costs $O(V^2)$ instead of $O(n)$ per step.
- (C) It works because the bigram likelihood depends on the data only through pair counts.
- (D) It would also work unchanged for a transformer with context 32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the run printed 1.9016 both ways.
- (B) Right: $26^2=676$ terms instead of about 71,000.
- (C) Right: counts are sufficient statistics for the bigram model.
- (D) Wrong: a long-context model needs counts of every 32-token context, which is as large as the data.

</details>

**Q44 (single).** `F.cross_entropy` expects which inputs?

- (A) Probabilities that sum to one.
- (B) Unnormalized logits; it applies `log_softmax` internally.
- (C) Log-probabilities.
- (D) One-hot targets only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: passing probabilities applies a second softmax and gives a wrong loss.
- (B) Right: it fuses `log_softmax` and `nll_loss` in a numerically stable way.
- (C) Wrong: that is the input of `F.nll_loss`.
- (D) Wrong: class indices are the usual targets (probability targets are also accepted).

</details>

## Part F — GPT architecture (Q45–Q58)

**Q45 (single).** In a pre-norm block, where is LayerNorm applied?

- (A) After adding the residual: `x = LN(x + f(x))`.
- (B) Before each sublayer: `x = x + f(LN(x))`, with a final LayerNorm before the output head.
- (C) Only once at the input.
- (D) Only on the attention weights.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is post-norm (the 2017 transformer).
- (B) Right: GPT-2 and later models use pre-norm plus a final LayerNorm.
- (C) Wrong: every sublayer has its own norm.
- (D) Wrong: normalization acts on activations.

</details>

**Q46 (multiple — select all that apply).** Why does weight tying (`lm_head.weight = tok_emb.weight`) help?

- (A) It saves $Vd$ parameters.
- (B) It often improves perplexity for small models.
- (C) It makes `model.parameters()` yield the matrix twice.
- (D) It shares one `Parameter` object between both modules.
- (E) It removes the need for the final LayerNorm.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: one matrix instead of two.
- (B) Right: Press and Wolf (2017) found this.
- (C) Wrong: `parameters()` deduplicates shared parameters.
- (D) Right: that is what the assignment does.
- (E) Wrong: the final LayerNorm is still needed.

</details>

**Q47 (single).** For an embedding module `e` and a linear head `h` with tied weights in a `ModuleDict`, what do `list(m.state_dict().keys())` and `len(list(m.parameters()))` return?

- (A) `['e.weight']` and 1
- (B) `['e.weight', 'h.weight']` and 1
- (C) `['e.weight', 'h.weight']` and 2
- (D) `['h.weight']` and 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the state dict keeps both names.
- (B) Right: both keys exist (pointing to the same storage), but the parameter is yielded once.
- (C) Wrong: `parameters()` deduplicates.
- (D) Wrong: both keys appear and the count is 1.

</details>

**Q48 (single).** How many parameters does the chapter's GPT have for $L=4$, $d=128$, $V=100$, $T_{\max}=64$ with tied weights? (Formula $L(12d^2+13d)+Vd+T_{\max}d+2d$.)

- (A) 786,432
- (B) 793,088
- (C) 814,336
- (D) 827,136

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that is $48d^2$ alone, the $12Ld^2$ approximation.
- (B) Wrong: that is the blocks only, $4(196{,}608+1{,}664)$.
- (C) Right: $793{,}088+12{,}800+8{,}192+256=814{,}336$.
- (D) Wrong: that adds an untied head ($Vd=12{,}800$) on top.

</details>

**Q49 (multiple — select all that apply).** Which pieces make up the $12d^2$ per block?

- (A) $3d^2$ for the fused Q, K, V projection.
- (B) $d^2$ for the attention output projection.
- (C) $8d^2$ for the two MLP matrices with hidden width $4d$.
- (D) $d^2$ for the LayerNorms.
- (E) $V d$ for the embedding.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $W_Q,W_K,W_V$ are each $d\times d$.
- (B) Right: one $d\times d$ matrix mixes the concatenated heads.
- (C) Right: $d\cdot4d+4d\cdot d$.
- (D) Wrong: LayerNorms have only $2d$ parameters each.
- (E) Wrong: embeddings are outside the blocks.

</details>

**Q50 (single).** Why does GPT-2 scale the initial weights of residual output projections by $1/\sqrt{2L}$?

- (A) To make attention sparse.
- (B) Because $2L$ branches add into the residual stream and their variances add; scaling keeps the stream's variance bounded with depth.
- (C) To speed up the softmax.
- (D) Because biases are zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: initialization scale does not make attention sparse.
- (B) Right: each block adds two branch outputs (attention and MLP).
- (C) Wrong: the softmax cost is unchanged.
- (D) Wrong: zero biases are unrelated.

</details>

**Q51 (single).** A model was initialized with the default `nn.Embedding` initialization $\mathcal N(0,1)$ and tied output weights ($d=64$, $V=26$). The chapter measured its initial loss on random targets. Approximately what was it?

- (A) 0.0
- (B) 3.26
- (C) about 61
- (D) NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that was the misleading value obtained when *inputs* were used as targets.
- (B) Wrong: $\ln 26=3.26$ is what the 0.02-std initialization gives.
- (C) Right: logits are about $\sqrt d$ times too large, so the softmax is very peaked and wrong; the run printed 61.01.
- (D) Wrong: the values are large but finite.

</details>

**Q52 (multiple — select all that apply).** The chapter's perturbation test changed input token 20 and compared logits. Which outcomes indicate a correct causal model?

- (A) Logits at positions 0–19 are exactly unchanged.
- (B) Logits at position 20 change.
- (C) Logits at positions 21 onward may change.
- (D) Logits at every position change by the same amount.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: earlier positions must not see the future (the run printed 0.0).
- (B) Right: position 20 reads its own input token.
- (C) Right: later positions attend to position 20.
- (D) Wrong: there is no reason for uniform changes, and earlier positions must not change at all.

</details>

**Q53 (single).** What is the most likely cause if training loss drops to nearly zero within a few hundred steps but generated text is garbage?

- (A) The learning rate is too small.
- (B) The causal mask is missing, so each position can read its own target.
- (C) The vocabulary is too large.
- (D) Weight tying is enabled.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a small learning rate makes loss fall slowly.
- (B) Right: leakage of the future makes training trivial while generation has no future to read.
- (C) Wrong: a large vocabulary makes training harder, not trivially easy.
- (D) Wrong: tying is standard.

</details>

**Q54 (single).** In `F.scaled_dot_product_attention(q, k, v, is_causal=True)` with `q` of shape `(B, H, T, d_h)`, what is the role of the scale?

- (A) Scores are divided by $\sqrt{d_h}$ so their variance does not grow with head dimension.
- (B) Scores are multiplied by $T$.
- (C) The output is divided by $H$.
- (D) There is no scaling.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the default scale is $1/\sqrt{d_h}$ (overridable with `scale=`).
- (B) Wrong: sequence length does not enter the scale.
- (C) Wrong: heads are concatenated, not averaged.
- (D) Wrong: see (A).

</details>

**Q55 (multiple — select all that apply).** Which statements about learned absolute position embeddings (`nn.Embedding(block_size, d)`) are true?

- (A) The model cannot process sequences longer than `block_size` without modification.
- (B) Passing positions `torch.arange(T)` with `T > block_size` raises `IndexError`.
- (C) They are added to token embeddings.
- (D) They make the attention scores translation-invariant.
- (E) Generation loops must crop the context to the last `block_size` tokens.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: there is no row for larger positions.
- (B) Right: "index out of range in self".
- (C) Right: GPT-2 adds them.
- (D) Wrong: relative schemes such as RoPE give (partial) translation invariance; absolute embeddings do not.
- (E) Right: `idx[:, -block_size:]`.

</details>

**Q56 (single).** In the chapter's `CausalSelfAttention`, `q, k, v = self.qkv(x).split(C, dim=2)` followed by `.view(B, T, H, C // H).transpose(1, 2)`. What shape does each have after the transpose?

- (A) `(B, T, H, C//H)`
- (B) `(B, H, T, C//H)`
- (C) `(H, B, T, C//H)`
- (D) `(B, C, T)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is before the transpose.
- (B) Right: heads move before time so attention is batched over $(B,H)$.
- (C) Wrong: the batch dimension stays first.
- (D) Wrong: the head split is lost.

</details>

**Q57 (multiple — select all that apply).** After attention, `y` has shape `(B, H, T, d_h)` with $T>1$. Which lines correctly produce the merged `(B, T, C)` tensor with $C=Hd_h$?

- (A) `y.transpose(1, 2).reshape(B, T, C)`
- (B) `y.transpose(1, 2).contiguous().view(B, T, C)`
- (C) `y.transpose(1, 2).view(B, T, C)`
- (D) `y.reshape(B, T, C)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: `reshape` copies when the strides do not allow a view.
- (B) Right: making the tensor contiguous first lets `view` succeed.
- (C) Wrong: the transposed tensor is not contiguous and merging the head and feature dimensions is incompatible with its strides, so `view` raises a `RuntimeError`.
- (D) Wrong: it runs but mixes values from different time steps and heads, because the head dimension is still before time: a silent bug.

</details>

**Q58 (multiple — select all that apply).** Which modern changes to the GPT-2 block are common?

- (A) RoPE instead of learned absolute positions.
- (B) RMSNorm instead of LayerNorm.
- (C) SwiGLU MLPs with hidden width around $\tfrac83 d$.
- (D) Removing the residual connections.
- (E) Grouped-query attention.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: rotary embeddings encode relative positions and extrapolate better.
- (B) Right: cheaper and works as well.
- (C) Right: the $\tfrac83$ width keeps the parameter count close to a $4d$ GELU MLP.
- (D) Wrong: residuals are essential for deep transformers.
- (E) Right: it shrinks the KV cache.

</details>

## Part G — Training the GPT (Q59–Q68)

**Q59 (multiple — select all that apply).** Which parameters are usually excluded from weight decay in LM training?

- (A) Biases.
- (B) LayerNorm weights and biases.
- (C) Attention projection matrices.
- (D) MLP weight matrices.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: decaying biases has no regularizing meaning.
- (B) Right: shrinking LayerNorm gains toward zero fights normalization.
- (C) Wrong: matrices are decayed.
- (D) Wrong: matrices are decayed.

</details>

**Q60 (single).** In the chapter's training run there were 10 decayed and 18 non-decayed tensors with `p.dim() >= 2` as the rule. Why were embedding matrices in the decayed group?

- (A) Because `nn.Embedding` is a subclass of `nn.Linear`.
- (B) Because the rule is purely by dimensionality and embedding weights are 2-D.
- (C) Because PyTorch decays embeddings automatically.
- (D) It is a bug that changes the results drastically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is not a subclass.
- (B) Right: the dimension rule (as in nanoGPT) decays every matrix, embeddings included; Exercise 16.7 shows a module-type rule if you want otherwise.
- (C) Wrong: decay is whatever the parameter groups say.
- (D) Wrong: it is a common, defensible choice.

</details>

**Q61 (single).** What does this print?

```python
# no-check
import torch
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.AdamW([p], lr=1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 10)
print(sched.get_last_lr())
```

- (A) `[0.001]`
- (B) `[0.0001]`
- (C) `[0.0]`
- (D) `[0.01]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the multiplier at step 0 is $1/10$.
- (B) Right: `LambdaLR` applies the lambda at construction: $10^{-3}\times(0+1)/10=10^{-4}$.
- (C) Wrong: this lambda never returns 0, which is why we used `(s+1)`.
- (D) Wrong: the multiplier is less than one.

</details>

**Q62 (single).** What does `torch.nn.utils.clip_grad_norm_(params, 1.0)` return when two parameters have gradients 3 and 4?

- (A) `tensor(1.)`, and gradients become 0.6 and 0.8.
- (B) `tensor(5.)`, and gradients become 0.6 and 0.8.
- (C) `tensor(5.)`, gradients unchanged.
- (D) `tensor(7.)`, gradients become 3/7 and 4/7.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the returned value is the norm *before* clipping.
- (B) Right: total norm $\sqrt{9+16}=5$; gradients are scaled by $1/5$ (up to a tiny epsilon).
- (C) Wrong: 5 > 1, so they are clipped.
- (D) Wrong: the norm is Euclidean, not the sum.

</details>

**Q63 (multiple — select all that apply).** Why use warmup at the beginning of LM training with Adam?

- (A) Adam's second-moment estimates are unreliable in the first steps.
- (B) Large early updates can blow up attention logits and destabilize training.
- (C) Warmup is required by `torch.optim.AdamW`.
- (D) Pre-norm transformers still benefit from it in practice.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: with few samples the denominator is noisy.
- (B) Right: one bad step early can cause loss spikes or divergence.
- (C) Wrong: the optimizer has no such requirement.
- (D) Right: pre-norm reduces but does not eliminate the need.

</details>

**Q64 (single).** Why do LM recipes often use $\beta_2=0.95$ instead of Adam's default 0.999?

- (A) It makes the optimizer use less memory.
- (B) A shorter memory for squared gradients reacts faster to sudden changes in gradient scale, reducing loss spikes.
- (C) It turns Adam into SGD.
- (D) It removes the need for gradient clipping in all cases.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: memory is identical.
- (B) Right: with 0.999 a sudden large gradient is divided by a stale small second moment.
- (C) Wrong: the algorithm is still Adam.
- (D) Wrong: clipping is still customary.

</details>

**Q65 (multiple — select all that apply).** Which belong in an honest `estimate_loss` function?

- (A) `model.eval()` before and `model.train()` after.
- (B) `torch.no_grad()` (or `torch.inference_mode()`).
- (C) Averaging over several batches.
- (D) Calling `optimizer.step()` after each evaluation batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: disables dropout during evaluation, then restores training mode.
- (B) Right: no graph is built, saving memory and time.
- (C) Right: single batches are noisy.
- (D) Wrong: evaluation must never update weights.

</details>

**Q66 (single).** Training and validation loss in the chapter's run tracked each other closely (0.3196 vs 0.3180). What does this indicate?

- (A) Severe overfitting.
- (B) No measurable overfitting; both splits come from the same distribution and the model is under-trained.
- (C) A data leak.
- (D) The validation set is too small to be meaningful.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: overfitting produces a gap with train loss lower.
- (B) Right: the grammar has few distinct sentences and the model is still improving.
- (C) Wrong: a positional split was used and the corpus is i.i.d. sentences; matching losses alone do not indicate leakage.
- (D) Wrong: 7,900 validation characters averaged over 10 batches are informative here.

</details>

**Q67 (multiple — select all that apply).** Which are LM-specific training bugs from the chapter?

- (A) Evaluating with dropout still active.
- (B) Overlapping windows across the train/validation split.
- (C) Sequences longer than `block_size` passed to learned position embeddings.
- (D) Including padded positions in the loss.
- (E) Using `torch.manual_seed`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: dropout makes evaluation noisy and pessimistic.
- (B) Right: leaks text.
- (C) Right: raises `IndexError` (or must be cropped).
- (D) Right: rewards predicting `<pad>`.
- (E) Wrong: seeding is good practice.

</details>

**Q68 (single).** How many tokens did the chapter's model see in 300 steps of batch size 32 and block size 32?

- (A) 9,600
- (B) 307,200
- (C) 1,024
- (D) 78,965

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is steps × batch, without the block size.
- (B) Right: $300\times32\times32=307{,}200$ tokens, about four passes over the training text.
- (C) Wrong: that is the tokens per batch.
- (D) Wrong: that is the corpus size.

</details>

## Part H — Decoding (Q69–Q80)

**Q69 (single).** What does `torch.softmax(torch.tensor([2., 0.]) / 0.5, -1)` return?

- (A) `tensor([0.8808, 0.1192])`
- (B) `tensor([0.9820, 0.0180])`
- (C) `tensor([0.5, 0.5])`
- (D) `tensor([1., 0.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the softmax at $\tau=1$.
- (B) Right: logits become $[4,0]$ and $e^4/(e^4+1)=0.9820$.
- (C) Wrong: that is the infinite-temperature limit.
- (D) Wrong: that is the zero-temperature limit.

</details>

**Q70 (multiple — select all that apply).** Which statements about temperature $\tau$ are true?

- (A) The entropy of $\mathrm{softmax}(\mathbf z/\tau)$ increases monotonically with $\tau$.
- (B) $dH/d\tau=\mathrm{Var}_p(\mathbf z)/\tau^3$.
- (C) $\tau\to0$ recovers greedy decoding.
- (D) `softmax(z / 0.0)` returns a one-hot vector in PyTorch.
- (E) Temperature changes the ranking of tokens.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: a consequence of (B).
- (B) Right: derived and verified with autograd in Exercise 16.5.
- (C) Right: mathematically, all mass concentrates on the arg-max.
- (D) Wrong: dividing by zero gives infinities and `inf - inf` produces NaN; implement $\tau=0$ as `argmax` explicitly.
- (E) Wrong: dividing by a positive constant preserves order.

</details>

**Q71 (single).** For probabilities `[0.6, 0.3, 0.1]` and top-$p=0.5$, which tokens does the rule "remove if the mass *before* the token is $\ge p$" keep?

- (A) None.
- (B) Only token 0.
- (C) Tokens 0 and 1.
- (D) All three.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the most likely token always has zero mass before it.
- (B) Right: mass before token 1 is 0.6 ≥ 0.5, so it is removed; token 0 is kept.
- (C) Wrong: token 0 alone already reaches 0.5.
- (D) Wrong: tokens 1 and 2 are removed.

</details>

**Q72 (single).** What goes wrong with the naive rule "remove if cumulative probability $> p$" on the same example (`[0.6, 0.3, 0.1]`, $p=0.5$)?

- (A) Nothing, it gives the same result.
- (B) It removes all three tokens, leaving a row of `-inf` and NaN probabilities.
- (C) It keeps all three tokens.
- (D) It keeps only token 2.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: cumulative sums are `[0.6, 0.9, 1.0]`, all above 0.5.
- (B) Right: every token is removed; `softmax` of all `-inf` is NaN and `torch.multinomial` then raises.
- (C) Wrong: the mask is all `True`.
- (D) Wrong: token 2 is removed too.

</details>

**Q73 (multiple — select all that apply).** What did the chapter's top-$p=0.9$ filter do on the 8-logit example whose $\tau=1$ probabilities were `[0.441, 0.268, 0.162, 0.060, ...]`?

- (A) It kept four tokens.
- (B) It kept exactly three tokens because they hold 0.871 of the mass.
- (C) The fourth token was needed because the first three held less than 0.9.
- (D) The kept probabilities were renormalized to 0.474, 0.287, 0.174, 0.064.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: 0.441, 0.268, 0.162 and 0.060 survive.
- (B) Wrong: 0.871 < 0.9, so a fourth token is needed.
- (C) Right: this is the "smallest set reaching $p$" rule.
- (D) Right: those are the printed values.

</details>

**Q74 (single).** Min-$p$ with $p_{\min}=0.1$ on probabilities `[0.5, 0.2, 0.04, 0.26]` keeps which tokens?

- (A) Tokens 0, 1, 3.
- (B) Token 0 only.
- (C) All tokens.
- (D) Tokens 0 and 3.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the threshold is $0.1\times0.5=0.05$; only 0.04 falls below it.
- (B) Wrong: the threshold is relative to the maximum, not equal to it.
- (C) Wrong: 0.04 < 0.05.
- (D) Wrong: 0.2 ≥ 0.05 is kept.

</details>

**Q75 (multiple — select all that apply).** Why did greedy decoding of the bigram model print "the the the ..."?

- (A) A deterministic map on a finite set of states must eventually enter a cycle.
- (B) The bigram model only sees the previous character.
- (C) Greedy decoding always maximizes the probability of the whole sequence.
- (D) Its distinct-2 diversity was very low (0.013).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: with state = previous character, the arg-max chain must repeat.
- (B) Right: the state space is just 26 characters.
- (C) Wrong: greedy maximizes each step, not the sequence; beam search can find better sequences (Exercise 16.12).
- (D) Right: only 1.3% of the generated character pairs were distinct.

</details>

**Q76 (single).** What does the CTRL repetition penalty with $\theta=2$ do to a logit of $-2$ for a token already generated?

- (A) Makes it $-1$.
- (B) Makes it $-4$.
- (C) Makes it $+1$.
- (D) Leaves it unchanged.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: dividing a negative logit would *raise* its probability.
- (B) Right: negative logits are multiplied by $\theta$, positive ones divided, so the token always becomes less likely.
- (C) Wrong: the sign does not flip.
- (D) Wrong: the rule applies to every token in the history.

</details>

**Q77 (multiple — select all that apply).** Which statements about beam search are correct?

- (A) Width 1 is greedy decoding.
- (B) A wider beam always returns a sequence at least as probable as a narrower one.
- (C) It is a good default for translation-like tasks with one right answer.
- (D) For open-ended text it tends to produce bland, repetitive output.
- (E) In Exercise 16.12, width 2 found a *less* probable sequence than greedy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Right: keeping only the single best hypothesis at each step is greedy decoding.
- (B) Wrong: beam search is not monotone in the width; the exercise shows a counterexample.
- (C) Right: there the most probable output is usually the correct one.
- (D) Right: high-probability text is often repetitive.
- (E) Right: −10.45 versus greedy −9.97.

</details>

**Q78 (multiple — select all that apply).** Why pass a dedicated `torch.Generator` to `torch.multinomial` in a sampling function?

- (A) It makes the samples reproducible.
- (B) Other code that consumes the global random stream (dropout, shuffling) no longer changes the samples.
- (C) It makes sampling faster.
- (D) In batched serving, one generator per request makes each request's samples independent of the batch composition.
- (E) It changes the sampling distribution.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: a seeded generator gives the same stream every run.
- (B) Right: the private stream is isolated from the global one.
- (C) Wrong: speed is unchanged.
- (D) Right: that is a common serving design.
- (E) Wrong: the distribution is the same; only the random stream differs.

</details>

**Q79 (multiple — select all that apply).** Exercise 16.15 compared token-level temperature with sequence-level tempering $p(\mathbf x)^{1/\tau}$. Which are correct?

- (A) They are different distributions in general.
- (B) Token-level tempering renormalizes each conditional locally.
- (C) Exact sequence-level tempering requires normalizers over all continuations, which is intractable for real LMs.
- (D) They coincide when the model is a product of independent per-position distributions.
- (E) Token-level tempering at $\tau<1$ always increases the probability of the most probable full sequence relative to sequence-level tempering.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the exercise printed 0.3077 vs 0.4656 for the same sequence.
- (B) Right: that is why uncertain branches are not penalized as a group.
- (C) Right: every prefix would need the sum of tempered probabilities of all its continuations.
- (D) Right: if $p(\mathbf x)=\prod_t p_t(x_t)$, tempering the product equals the product of tempered factors.
- (E) Wrong: in the exercise, the most probable sequence $(1,0)$ received *less* probability from token-level tempering.

</details>

**Q80 (single).** What is the usual order of operations in a sampling pipeline?

- (A) Sample → temperature → top-$k$.
- (B) Repetition penalty → temperature → top-$k$ → top-$p$/min-$p$ → sample.
- (C) Top-$p$ → repetition penalty → softmax → temperature.
- (D) Order does not matter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: filtering must happen before sampling.
- (B) Right: this is the order used by common libraries.
- (C) Wrong: temperature after softmax is not the same operation.
- (D) Wrong: for example, top-$p$ before or after temperature selects different sets.

</details>

## Part I — The KV cache, MQA and GQA (Q81–Q90)

**Q81 (single).** Why can keys and values of past positions be cached in a causal decoder?

- (A) Because they are constant across training.
- (B) Because position $s$ only attends to positions $\le s$, so its keys and values never change when tokens are appended.
- (C) Because queries are cached too.
- (D) Because attention is linear.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: they depend on the input sequence.
- (B) Right: all layers' activations at old positions are unchanged by new tokens.
- (C) Wrong: only the new query is needed.
- (D) Wrong: attention is not linear; causality is what matters.

</details>

**Q82 (multiple — select all that apply).** Which statements about prefill and decode are correct?

- (A) Prefill processes the prompt in one parallel pass and is compute-bound.
- (B) Decode processes one token per step and is memory-bandwidth-bound.
- (C) The new token's position index equals the current cache length.
- (D) Decode recomputes keys for all previous tokens.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: all prompt tokens are processed with large matrix multiplications at once.
- (B) Right: each step reads all weights and the whole cache.
- (C) Right: with absolute positions or RoPE you must pass `start_pos`.
- (D) Wrong: that is exactly what the cache avoids.

</details>

**Q83 (single).** With `q` of length 2 and `k` of length 5, what does `F.scaled_dot_product_attention(q, k, v, is_causal=True)` allow?

- (A) Query 0 attends to keys 0–3, query 1 to keys 0–4 (bottom-right aligned).
- (B) Query 0 attends to key 0, query 1 to keys 0–1 (top-left aligned).
- (C) Both queries attend to all keys.
- (D) It raises an error for unequal lengths.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the mask you *need* for appending two queries to three cached positions.
- (B) Right: `is_causal=True` uses `ones(L, S).tril()`, aligned to the top-left; for $T_q\ne T_k$ you must pass an explicit mask.
- (C) Wrong: a mask is applied.
- (D) Wrong: no error is raised, which is why the bug is silent.

</details>

**Q84 (single).** In the chapter's chunked-prefill test, using `is_causal=True` for an 8-token chunk appended to an 8-token cache gave logits off by about what?

- (A) $10^{-7}$
- (B) $0.42$
- (C) Exactly 0
- (D) It raised an error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that was the error of the correct bottom-right mask.
- (B) Right: 4.17e-01, a real bug.
- (C) Wrong: the queries were denied access to most cached keys.
- (D) Wrong: it runs silently.

</details>

**Q85 (single).** How large is the KV cache in bf16 for $L=24$ layers, $n_{\text{kv}}d_h=2048$, context 2048, batch 8?

- (A) 0.75 GiB
- (B) 1.5 GiB
- (C) 3.0 GiB
- (D) 6.0 GiB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: off by a factor of 4.
- (B) Wrong: forgets the factor 2 for keys *and* values.
- (C) Right: $2\times24\times8\times2048\times2048\times2$ bytes $=3{,}221{,}225{,}472$ bytes $=3$ GiB.
- (D) Wrong: that would be fp32.

</details>

**Q86 (multiple — select all that apply).** Compared with multi-head attention with $H$ kv heads, which are true?

- (A) MQA uses one key/value head shared by all query heads.
- (B) GQA with $n_{\text{kv}}=8$ for $H=32$ shrinks the cache 4×.
- (C) GQA with $n_{\text{kv}}=H$ is ordinary MHA.
- (D) MQA reduces the number of query heads.
- (E) GQA reduces the parameters of the KV projection.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: $n_{\text{kv}}=1$.
- (B) Right: cache size is proportional to $n_{\text{kv}}$.
- (C) Right: one kv head per query head.
- (D) Wrong: query heads stay; only kv heads are shared.
- (E) Right: Exercise 16.14 counted 655,360 versus 1,048,576 weights.

</details>

**Q87 (single).** With 8 query heads and 2 kv heads, `k.repeat_interleave(4, dim=1)` assigns query head 5 to which kv head?

- (A) 0
- (B) 1
- (C) 5
- (D) 3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: heads 0–3 use kv head 0.
- (B) Right: heads 4–7 use kv head 1, i.e. $5 // 4 = 1$.
- (C) Wrong: there are only 2 kv heads.
- (D) Wrong: there is no kv head 3.

</details>

**Q88 (multiple — select all that apply).** For a tensor with 2 heads `[h0, h1]`, which are correct?

- (A) `repeat_interleave(2, dim=1)` gives `[h0, h0, h1, h1]`.
- (B) `repeat(1, 2, 1, 1)` gives `[h0, h1, h0, h1]`.
- (C) Both layouts are interchangeable for a pretrained GQA checkpoint.
- (D) `enable_gqa=True` in SDPA matches the `repeat_interleave` convention.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: each head is repeated in place.
- (B) Right: the whole head block is tiled.
- (C) Wrong: the grouping changes which query heads share a kv head, so the checkpoint's semantics break.
- (D) Right: the chapter measured a difference of exactly 0.0.

</details>

**Q89 (single).** In the chapter's timing test, why did greedy generation give identical tokens with and without the cache?

- (A) Because the cache is an exact reorganization of the same computation, not an approximation.
- (B) Because the model was untrained.
- (C) Because greedy decoding ignores logits.
- (D) By coincidence.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: logits agree to round-off, so arg-maxes agree.
- (B) Wrong: training status is irrelevant.
- (C) Wrong: greedy takes the arg-max of the logits.
- (D) Wrong: it is guaranteed (barring exact ties under round-off).

</details>

**Q90 (multiple — select all that apply).** Which techniques reduce memory or latency in LM serving?

- (A) Paged attention with fixed-size cache blocks.
- (B) Sliding-window attention with a rolling buffer.
- (C) Quantizing the KV cache to int8 or fp8.
- (D) Speculative decoding with a draft model.
- (E) Increasing `block_size` of a trained model at inference.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: avoids fragmentation and enables prefix sharing.
- (B) Right: caps cache length.
- (C) Right: halves or quarters cache memory.
- (D) Right: reduces latency by verifying several tokens in one target pass.
- (E) Wrong: it increases memory and, with learned positions, is not even possible without new embeddings.

</details>

## Part J — Evaluation and scaling (Q91–Q100)

**Q91 (single).** Why is a sliding-window (strided) evaluation lower than non-overlapping chunks for the same model?

- (A) It uses a different model.
- (B) Fewer tokens are predicted with truncated context.
- (C) It counts each token several times.
- (D) It ignores the hardest tokens.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the model is the same.
- (B) Right: with non-overlapping chunks the first tokens of each chunk see almost no context.
- (C) Wrong: each target is scored exactly once (the chapter checked 3,000 targets for every protocol).
- (D) Wrong: all targets are scored.

</details>

**Q92 (multiple — select all that apply).** Which are true about evaluating LMs?

- (A) Contamination of benchmarks by training data inflates scores.
- (B) Multiple-choice benchmarks are often scored by comparing log-likelihoods of answer continuations.
- (C) Perplexity always predicts downstream accuracy perfectly.
- (D) Near-duplicate detection (for example MinHash) helps prevent contamination.
- (E) The evaluation protocol (context length, stride) should be reported with the number.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Right: the model may have memorized the test items.
- (B) Right: often length-normalized.
- (C) Wrong: they usually correlate, but not perfectly.
- (D) Right: hashing $n$-gram shingles finds near-duplicate documents cheaply.
- (E) Right: the same model gave 0.3426 or 0.2390 nats/char depending on the protocol.

</details>

**Q93 (single).** Approximately how many FLOPs does training a 1-billion-parameter model on 20 billion tokens cost?

- (A) $2\times10^{19}$
- (B) $1.2\times10^{20}$
- (C) $6\times10^{9}$
- (D) $4\times10^{20}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is $ND$ without the factor 6.
- (B) Right: $6ND=6\times10^9\times2\times10^{10}=1.2\times10^{20}$.
- (C) Wrong: that ignores the number of tokens.
- (D) Wrong: overestimates the factor.

</details>

**Q94 (multiple — select all that apply).** Where does the factor 6 in $C\approx6ND$ come from?

- (A) About 2 FLOPs per parameter per token in the forward pass (multiply and add).
- (B) About 4 FLOPs per parameter per token in the backward pass (gradients with respect to activations and to weights).
- (C) Six attention heads.
- (D) Adam's two moment buffers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: one multiplication and one addition per weight per token.
- (B) Right: two matrix products of the forward's size.
- (C) Wrong: the head count is irrelevant.
- (D) Wrong: optimizer updates are $O(N)$ per *step*, negligible compared to $O(ND)$.

</details>

**Q95 (single).** According to the Chinchilla analysis, roughly how many training tokens are compute-optimal for a 7-billion-parameter model?

- (A) 7 billion
- (B) 140 billion
- (C) 1 trillion
- (D) 20 billion

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: one token per parameter is far too few.
- (B) Right: about $20N=140$B tokens.
- (C) Wrong: many models are trained that long on purpose, but that exceeds the compute-optimal point.
- (D) Wrong: that is $20\times10^9$, a factor 7 too small.

</details>

**Q96 (single).** How many bytes per parameter does Adam training in mixed precision (bf16 weights and gradients, fp32 master copy and moments) need, before activations?

- (A) 2
- (B) 4
- (C) 12
- (D) 16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: D.**

- (A) Wrong: only the bf16 weights.
- (B) Wrong: bf16 weights plus gradients.
- (C) Wrong: forgets the bf16 working copies.
- (D) Right: $2+2+4+4+4=16$.

</details>

**Q97 (multiple — select all that apply).** What does instantiating a model under `with torch.device("meta"):` give you?

- (A) Exact parameter counts and shapes without allocating memory.
- (B) A model ready to train.
- (C) A way to plan very large models on a laptop.
- (D) Tensors whose values can be printed.
- (E) A model that can be materialized later with `to_empty` and re-initialization.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Right: the chapter counted GPT-2 XL's 1557.6 M parameters this way.
- (B) Wrong: meta tensors have no data.
- (C) Right: shapes and counts are available without allocating any memory.
- (D) Wrong: there are no values.
- (E) Right: then run your initializer or load weights with `assign=True`.

</details>

**Q98 (single).** GPT-2 small has 124.4M parameters, but $12Ld^2$ gives only 84.9M. What accounts for most of the difference?

- (A) Biases account for the difference.
- (B) The token embedding ($50257\times768\approx38.6$M) and position embedding are not part of $12Ld^2$.
- (C) LayerNorms dominate.
- (D) Attention matrices are stored.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: biases add only a few hundred thousand.
- (B) Right: at this size embeddings are nearly a third of the model.
- (C) Wrong: LayerNorms have $2d$ parameters each.
- (D) Wrong: attention matrices are activations, not parameters.

</details>

**Q99 (single).** A 7B model in fp16 is served at batch size 1 on a GPU with 2 TB/s memory bandwidth. What is a rough upper bound on decoding speed?

- (A) About 14 tokens/s
- (B) About 143 tokens/s
- (C) About 2,000 tokens/s
- (D) Unlimited; decoding is compute-bound.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the 70B estimate.
- (B) Right: each token reads 14 GB of weights; $2\times10^{12}/1.4\times10^{10}\approx143$.
- (C) Wrong: ignores the weight reads.
- (D) Wrong: at batch size 1, decoding is bandwidth-bound.

</details>

**Q100 (multiple — select all that apply).** Which statements about scaling laws are correct?

- (A) Loss falls approximately as a power law in parameters, data and compute over many orders of magnitude.
- (B) For fixed compute, Chinchilla found parameters and tokens should grow together.
- (C) Training far beyond 20 tokens per parameter can be rational because smaller models are cheaper to serve.
- (D) Scaling laws imply loss can fall below the data's entropy.
- (E) Attention FLOPs are negligible at all context lengths.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: Kaplan et al. (2020).
- (B) Right: Hoffmann et al. (2022).
- (C) Right: inference cost dominates for widely used models.
- (D) Wrong: fits include an irreducible term.
- (E) Wrong: attention cost grows with context and matters when $T\gtrsim 8d$.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can build, train, decode and serve a GPT from scratch and reason about its costs. |
| 75–89 | Strong: revisit the sections behind the questions you missed, especially decoding edge cases and the KV-cache mask. |
| 60–74 | Working knowledge: redo the worked examples and Exercises 16.7–16.13 before moving on. |
| below 60 | Re-read [Chapter 16](../chapters/16-language-models.md) section by section and run every code block yourself. |
