# Chapter 15 quiz — Attention and transformers from scratch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 15](../chapters/15-attention-transformers.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options — select all of them. Work each question before opening the answer; every explanation discusses all options. Outputs and error behaviour claimed in the answers were checked with PyTorch 2.x on CPU.

---

## Part A — Attention as a soft lookup (Q1–Q8)

**Q1 (multiple — select all that apply).** The output of attention for one query is

- (A) the value of the single best-matching key
- (B) a convex combination of the values, weighted by a softmax over query–key scores
- (C) the sum of all keys
- (D) $\mathrm{softmax}(q^\top K^\top/\sqrt{d_k})\,V$ for scaled dot-product attention

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.**

- (A) That is a hard lookup, the $\beta\to\infty$ limit.
- (B) Correct: weights are non-negative and sum to one.
- (C) Keys determine weights; values are averaged.
- (D) Correct: the formula form of (B) for the scaled dot-product score.

</details>

**Q2 (single).** In Section 15.1, increasing the inverse temperature $\beta$ from 0.5 to 10 changed the output from about 22 to about 10. Why?

- (A) Larger $\beta$ makes the softmax sharper, concentrating weight on the best-matching key (value 10)
- (B) Larger $\beta$ scales the values
- (C) Larger $\beta$ adds noise
- (D) Larger $\beta$ normalises the query

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Weights went from (0.37, 0.26, 0.15, 0.22) to (0.999, 0.001, 0, 0).

- (A) Correct.
- (B) Values are unchanged.
- (C) Deterministic.
- (D) The query is unchanged.

</details>

**Q3 (multiple — select all that apply).** Which score functions have been used for attention?

- (A) Additive: $w^\top\tanh(W_qq+W_kk)$
- (B) Dot product: $q^\top k$
- (C) Scaled dot product: $q^\top k/\sqrt{d_k}$
- (D) Negative squared distance (Gaussian kernel), as in Nadaraya–Watson regression
- (E) The number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Bahdanau.
- (B) Luong.
- (C) Vaswani et al.
- (D) Kernel regression is attention with this score (Section 15.1).
- (E) Meaningless.

</details>

**Q4 (single).** Why did dot-product scores replace additive ones in practice?

- (A) They are more accurate in every case
- (B) All scores of a batch are one matrix multiplication, which is fast and memory-light compared with forming all query–key pairs through a tanh layer
- (C) Additive attention cannot be masked
- (D) Dot products are always positive

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Additive attention broadcasts to $(N,L_q,L_k,H)$ (Exercise 15.9).

- (A) Quality is similar; speed differs.
- (B) Correct.
- (C) Both can be masked.
- (D) Dot products can be negative.

</details>

**Q5 (multiple — select all that apply).** What problem did Bahdanau attention solve for seq2seq RNNs?

- (A) The fixed-size context-vector bottleneck
- (B) The need for any recurrence
- (C) Difficulty aligning output tokens with relevant input positions
- (D) The need for a softmax output
- (E) The need for training data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct.
- (B) Bahdanau's model was still an RNN; removing recurrence was the transformer's step.
- (C) Correct: attention learns soft alignments.
- (D), (E) Unrelated.

</details>

**Q6 (single).** Nadaraya–Watson kernel regression with a Gaussian kernel is attention where

- (A) queries are test inputs, keys are training inputs, values are training targets
- (B) queries are targets, keys are test inputs
- (C) there are no values
- (D) the softmax is replaced by a max

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Scores $-\|q-k\|^2/2h^2$, softmax-normalised.

- (A) Correct.
- (B) Roles reversed.
- (C) Training targets are the values.
- (D) The kernel weights are normalised sums, i.e. a softmax.

</details>

**Q7 (multiple — select all that apply).** The attention weights of one query

- (A) sum to 1 and are non-negative
- (B) sum to $d_k$
- (C) can be negative
- (D) form a probability distribution over the keys

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.**

- (A) Correct (checked in Section 15.2).
- (B) No.
- (C) Softmax outputs are positive.
- (D) Correct: non-negative and summing to one.

</details>

**Q8 (multiple — select all that apply).** Which statements describe the transformer's departure from RNNs?

- (A) Every position can attend to every other position directly
- (B) All positions are processed in parallel during training
- (C) The path length between any two positions is $O(1)$ layers
- (D) Memory and time of self-attention grow linearly with sequence length
- (E) No recurrence is used

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct.
- (D) They grow quadratically for exact attention.

</details>

---

## Part B — Scaled dot-product attention (Q9–Q20)

**Q9 (single).** If $q,k\in\mathbb R^{d}$ have i.i.d. zero-mean unit-variance entries, $\mathrm{Var}(q^\top k)$ is

- (A) 1
- (B) $\sqrt d$
- (C) $d$
- (D) $d^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** A sum of $d$ independent products each with variance 1 (measured 64.2 for $d=64$).

- (A) Only after dividing by $\sqrt d$.
- (B) That is the standard deviation.
- (C) Correct.
- (D) No.

</details>

**Q10 (single).** Without the $1/\sqrt{d_k}$ factor and with large $d_k$,

- (A) the softmax becomes nearly one-hot and its gradients nearly vanish
- (B) the softmax becomes uniform
- (C) attention becomes linear
- (D) nothing changes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** With $d_k=256$ the entropy was 0.26 nats (vs 3.07 with scaling) and the score gradients four times smaller.

- (A) Correct.
- (B) The opposite.
- (C) No.
- (D) Section 15.2 showed large differences.

</details>

**Q11 (single).** Shape of `F.scaled_dot_product_attention(q, k, v)` for `q` $(2,4,6,16)$, `k` $(2,4,9,16)$, `v` $(2,4,9,32)$?

- (A) $(2,4,6,32)$
- (B) $(2,4,9,32)$
- (C) $(2,4,6,16)$
- (D) $(2,4,6,9)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** One output per query, with the value dimension.

- (A) Correct.
- (B) One per key would be wrong.
- (C) The value dimension is 32.
- (D) That is the shape of the attention weights.

</details>

**Q12 (multiple — select all that apply).** Self-attention without positional information is

- (A) permutation-equivariant: $\mathrm{SA}(PX)=P\,\mathrm{SA}(X)$
- (B) permutation-invariant after mean pooling
- (C) sensitive to word order
- (D) a natural model for sets of particles
- (E) translation-equivariant in the CNN sense only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct (checked in Section 15.2).
- (B) Correct.
- (C) It is blind to order.
- (D) Correct.
- (E) It is equivariant to *all* permutations, a much larger group than shifts.

</details>

**Q13 (single).** Memory for storing the scores of self-attention with batch $N$, heads $h$, length $L$ in float32 is

- (A) $4NhL$ bytes
- (B) $4NhL^2$ bytes
- (C) $4NL^2$ bytes, independent of heads
- (D) $4hL^3$ bytes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** For $N=1,h=4,L=1024$: 16 MiB (Section 15.7).

- (A) Linear only for fused kernels that never store scores.
- (B) Correct.
- (C) Each head has its own matrix.
- (D) No.

</details>

**Q14 (multiple — select all that apply).** Which line correctly implements masked attention scores (mask True = allowed)?

- (A) `scores.masked_fill(mask, float("-inf"))`
- (B) `scores.masked_fill(~mask, float("-inf"))`
- (C) `scores * mask`
- (D) `scores + torch.zeros_like(scores).masked_fill(~mask, float("-inf"))`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.**

- (A) Blocks the allowed positions.
- (B) Correct.
- (C) A zero score still gets weight $e^0$.
- (D) Correct: an additive float mask built from the boolean one; same result as (B).

</details>

**Q15 (multiple — select all that apply).** Cross-attention differs from self-attention in that

- (A) queries come from one sequence and keys/values from another
- (B) $L_q$ and $L_k$ may differ
- (C) it needs a causal mask on the keys
- (D) it is used by decoders to read the encoder output
- (E) it cannot use multiple heads

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) The encoder output is fully visible; only padding masks apply.
- (E) Multi-head cross-attention is standard.

</details>

**Q16 (single).** Why use `-inf` and not `-1e9` for masked scores in half precision?

- (A) `-1e9` overflows the float16 range, and finite large negatives can behave inconsistently after scaling; `-inf` is exact
- (B) `-inf` is faster
- (C) `-1e9` is positive in float16
- (D) There is no difference

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Float16's maximum magnitude is 65504.

- (A) Correct.
- (B) No speed difference.
- (C) The sign is preserved; the magnitude overflows to `-inf` anyway.
- (D) In float32 `-1e9` usually works; in float16 it is fragile.

</details>

**Q17 (multiple — select all that apply).** The softmax inside attention is numerically safe for large scores because

- (A) PyTorch subtracts the row maximum before exponentiating
- (B) scores are always small
- (C) float32 cannot overflow
- (D) softmax is unchanged when the same constant is subtracted from every score of a row

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.** The log-sum-exp trick ([Chapter 6](../chapters/06-numerics-linalg.md)).

- (A) Correct.
- (B) Scores can be large.
- (C) $e^{100}$ overflows float32.
- (D) Correct: this invariance is what makes subtracting the maximum legitimate.

</details>

**Q18 (multiple — select all that apply).** The Jacobian of softmax, $\mathrm{diag}(\alpha)-\alpha\alpha^\top$,

- (A) is nearly zero when $\alpha$ is nearly one-hot
- (B) is largest (in norm) for more spread-out distributions
- (C) explains why saturated attention learns slowly
- (D) is the identity
- (E) has rows summing to zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) For $\alpha=e_i$: $\mathrm{diag}(e_i)-e_ie_i^\top=0$.
- (B) Correct, qualitatively.
- (C) Correct.
- (D) No.
- (E) Correct: shifting all scores by a constant does not change $\alpha$.

</details>

**Q19 (single).** `q @ k.transpose(-2, -1)` for `q, k` of shape $(N,h,L,d)$ produces

- (A) $(N,h,d,d)$
- (B) $(N,h,L,L)$
- (C) $(N,L,L)$
- (D) an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Batched matmul over the leading $(N,h)$ dimensions.

- (A) That would be `k.transpose(-2, -1) @ q`.
- (B) Correct.
- (C) The head dimension remains.
- (D) Shapes are compatible.

</details>

**Q20 (multiple — select all that apply).** `F.scaled_dot_product_attention(q, k, v, scale=0.5)` uses

- (A) $1/\sqrt d$ anyway
- (B) 0.5 instead of $1/\sqrt d$
- (C) $0.5/\sqrt d$
- (D) the score $0.5\,q^\top k$ inside the softmax

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** `scale` (keyword-only) overrides the default.

- (A), (C) No.
- (B) Correct.
- (D) Correct: the score computation that (B) implies. Dropout is set by `dropout_p`.

</details>

---

## Part C — Masks (Q21–Q34)

**Q21 (single).** In `F.scaled_dot_product_attention`, a boolean `attn_mask` value of True means

- (A) the position is masked out
- (B) the position may be attended to
- (C) the position is padding
- (D) the mask is ignored

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the `nn.MultiheadAttention` / `nn.Transformer` convention.
- (B) Correct.
- (C), (D) No.

</details>

**Q22 (single).** In `nn.MultiheadAttention(..., key_padding_mask=pad)`, True in `pad` means

- (A) attend to this key
- (B) ignore this key
- (C) this query is padding
- (D) causal

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The opposite of the functional convention.
- (B) Correct.
- (C) The key padding mask acts on keys.
- (D) No.

</details>

**Q23 (single).** `nn.Transformer.generate_square_subsequent_mask(3)` returns

- (A) a boolean lower-triangular matrix
- (B) a float matrix with 0 on and below the diagonal and `-inf` above
- (C) a float matrix with `-inf` on and below the diagonal
- (D) an identity matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Printed in Section 15.3.

- (A) It is float, not bool.
- (B) Correct.
- (C) Reversed.
- (D) No.

</details>

**Q24 (multiple — select all that apply).** Which masks make position $i$ attend only to positions $j\le i$?

- (A) Boolean `torch.ones(L, L, dtype=torch.bool).tril()` in `F.scaled_dot_product_attention`
- (B) `is_causal=True` in `F.scaled_dot_product_attention` (with $L_q=L_k$)
- (C) `~torch.ones(L, L, dtype=torch.bool).tril()` as `attn_mask` in `nn.MultiheadAttention`
- (D) `generate_square_subsequent_mask(L)` as `attn_mask` in either API
- (E) `torch.ones(L, L, dtype=torch.bool).triu()` in `F.scaled_dot_product_attention`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) True = allowed, lower triangle.
- (B) Equivalent (verified).
- (C) In MHA True = masked, so the complement of the lower triangle masks the future.
- (D) Float masks are additive in both APIs.
- (E) The upper triangle would let position $i$ see only $j\ge i$ — the future.

</details>

**Q25 (single).** You pass a `key_padding_mask` with True for **valid** tokens to `nn.MultiheadAttention`. What happens?

- (A) An error
- (B) The model attends only to padding (or to nothing), silently
- (C) PyTorch detects and fixes the convention
- (D) Nothing changes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 15.3 printed zero weight on the real keys.

- (A) No validation of semantics is possible.
- (B) Correct.
- (C) No.
- (D) The outputs change completely.

</details>

**Q26 (single).** In our PyTorch 2.x run, a query row with every key masked gave

- (A) NaN in both `F.scaled_dot_product_attention` and `nn.MultiheadAttention`
- (B) zeros from `F.scaled_dot_product_attention` and NaN from `nn.MultiheadAttention`
- (C) uniform weights in both
- (D) an error in both

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Behaviour differs between implementations and versions; robust code avoids fully masked rows.

- (A) The functional call returned zeros here (older versions returned NaN).
- (B) Correct.
- (C) No.
- (D) Neither raised.

</details>

**Q27 (multiple — select all that apply).** A padding mask `pad` of shape $(N, L)$ (True = pad) must be combined with a causal mask for `F.scaled_dot_product_attention`. Which expressions are correct (True = allowed)?

- (A) `causal[None, None] & ~pad[:, None, None, :]`
- (B) `causal & ~pad`
- (C) `torch.zeros(N, 1, L, L).masked_fill(~(causal[None, None] & ~pad[:, None, None, :]), float("-inf"))`
- (D) `causal[None, None] | pad[:, None, None, :]`
- (E) `causal[None, None] & ~pad[:, None, :, None]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: broadcasts to $(N,1,L,L)$, masking pad *keys* (last dimension).
- (B) $(L,L)$ and $(N,L)$ broadcast wrongly (or fail).
- (C) Correct: the float version of (A).
- (D) OR with padding *allows* pad keys.
- (E) Masks pad *queries* instead of keys, leaving pad keys visible and producing fully masked rows.

</details>

**Q28 (single).** What happens with `F.scaled_dot_product_attention(q, k, v, attn_mask=m, is_causal=True)`?

- (A) Both masks are combined
- (B) A `RuntimeError` saying an explicit `attn_mask` should not be set when `is_causal=True`
- (C) `is_causal` is ignored
- (D) `attn_mask` is ignored

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Combine them yourself into one mask.

- (A) Not automatically.
- (B) Correct (checked in PyTorch 2.x).
- (C), (D) No silent choice is made.

</details>

**Q29 (single).** For cross-attention in an encoder–decoder model, which mask applies to the encoder keys?

- (A) The causal mask
- (B) The encoder's padding mask (`memory_key_padding_mask`)
- (C) No mask can be used
- (D) The decoder's padding mask

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The whole source is visible.
- (B) Correct.
- (C) Padding masks are needed.
- (D) That masks decoder keys in self-attention.

</details>

**Q30 (multiple — select all that apply).** Why are float masks (0 / `-inf`) recommended when mixing APIs?

- (A) Their meaning (additive) is the same in `F.scaled_dot_product_attention`, `nn.MultiheadAttention` and `nn.Transformer`
- (B) They are always faster
- (C) They avoid the opposite boolean conventions
- (D) They can encode soft biases such as ALiBi
- (E) They cannot produce NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C) Correct.
- (B) Booleans can be faster for some fused kernels.
- (D) Correct: any additive bias.
- (E) A row of all `-inf` still produces NaN in a naive softmax.

</details>

**Q31 (single).** In Section 15.3, query 4 of the second sequence (length 3) had MHA weights `[0.417, 0.323, 0.26, 0.0, 0.0]`. What does this show?

- (A) The causal mask failed
- (B) Pad keys 3 and 4 receive zero weight; the (pad) query still attends to the three real keys before it
- (C) The query attends to the future
- (D) The weights do not sum to 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Query 4 may see keys 0–4 causally; padding removes 3 and 4.
- (B) Correct.
- (C) Keys after 4 do not exist.
- (D) They sum to 1.

</details>

**Q32 (single).** A padding mask of shape $(N,L)$ is passed directly as `attn_mask` to `F.scaled_dot_product_attention` with $q$ of shape $(N,h,L,d)$. The problem is

- (A) none
- (B) it broadcasts as $(1,1,N,L)$ (if at all), i.e. along the query dimension of each batch, not per batch element
- (C) booleans are not accepted
- (D) it is automatically reshaped

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Right-aligned broadcasting treats the first dimension as queries. Reshape to $(N,1,1,L)$.

- (A) Silent misuse when $N=L$, an error otherwise.
- (B) Correct.
- (C) Booleans are accepted.
- (D) No automatic reshaping.

</details>

**Q33 (multiple — select all that apply).** Which are consequences of training a decoder without a causal mask?

- (A) Training loss becomes very low
- (B) Generation quality is poor
- (C) The model learns to copy the next token from its input
- (D) Training is slower
- (E) Nothing, the model learns causality by itself

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct: information leaks from the future.
- (D) Speed is unchanged.
- (E) It has no reason to.

</details>

**Q34 (single).** Why should outputs at pad *query* positions be ignored in the loss?

- (A) They are always NaN
- (B) They are meaningless (computed for positions that do not exist) and may be zero, garbage or NaN depending on the implementation
- (C) They are too expensive
- (D) They are always equal to the last valid output

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** For example, the nested-tensor fast path returns zeros there.

- (A) Not always.
- (B) Correct.
- (C) Cost is not the issue.
- (D) No.

</details>

---

## Part D — Multi-head attention (Q35–Q46)

**Q35 (single).** Number of parameters of `nn.MultiheadAttention(64, 8)`?

- (A) 16,384
- (B) 16,640
- (C) 4,160
- (D) 133,120

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $4E^2+4E=16384+256$.

- (A) Without biases.
- (B) Correct (Exercise 15.2).
- (C) One projection.
- (D) Multiplies by the number of heads, which does not change the count.

</details>

**Q36 (single).** `in_proj_weight` of `nn.MultiheadAttention(E, h)` has shape

- (A) $(E, E)$
- (B) $(3E, E)$
- (C) $(E, 3E)$
- (D) $(h, E, E/h)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $[W_Q;W_K;W_V]$ stacked, used as $y=xW^\top$.

- (A) One projection.
- (B) Correct.
- (C) Transposed.
- (D) Heads are not stored separately.

</details>

**Q37 (multiple — select all that apply).** Which reshapes correctly split $(N, L, E)$ into heads $(N, h, L, E/h)$?

- (A) `t.view(N, L, h, E // h).transpose(1, 2)`
- (B) `t.view(N, h, L, E // h)`
- (C) `t.reshape(N, L, h, -1).permute(0, 2, 1, 3)`
- (D) `t.transpose(1, 2).view(N, h, L, E // h)`
- (E) `einops`-style `rearrange(t, "n l (h d) -> n h l d", h=h)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Correct.
- (B) Runs but scrambles positions and features (the classic bug).
- (C) Correct.
- (D) Transposing first makes the tensor non-contiguous, so `view` fails, and the order would be wrong anyway.
- (E) Correct (with the einops package, not part of PyTorch).

</details>

**Q38 (multiple — select all that apply).** Heads are merged back with `y.transpose(1, 2).reshape(N, L, E)`. Why `reshape` rather than `view`?

- (A) `view` is deprecated
- (B) After `transpose` the tensor is non-contiguous; `view` would raise an error
- (C) `reshape` is faster
- (D) `.contiguous().view(N, L, E)` would work too

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** `reshape` copies when needed ([Chapter 3](../chapters/03-tensors-advanced.md)).

- (A) Not deprecated.
- (B) Correct.
- (C) It may copy, so not faster.
- (D) Correct: making the tensor contiguous first allows `view` (this is what `reshape` does internally when needed).

</details>

**Q39 (single).** The attention weights returned by `nn.MultiheadAttention` by default have shape

- (A) $(N, h, L_q, L_k)$
- (B) $(N, L_q, L_k)$, averaged over heads
- (C) $(L_q, L_k)$
- (D) none; weights are not returned by default

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `average_attn_weights=True` and `need_weights=True` by default.

- (A) With `average_attn_weights=False`.
- (B) Correct.
- (C) The batch dimension is kept.
- (D) They are returned unless `need_weights=False`.

</details>

**Q40 (multiple — select all that apply).** Why pass `need_weights=False` when you do not need the weights?

- (A) It enables faster fused attention kernels
- (B) It returns `None` for the weights
- (C) It changes the attention output
- (D) It saves memory
- (E) It disables masking

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) Same output.
- (E) Masks still apply.

</details>

**Q41 (single).** `nn.MultiheadAttention(16, 4, kdim=10, vdim=12)` stores

- (A) a packed `in_proj_weight` of shape $(48, 16)$
- (B) separate `q_proj_weight` $(16,16)$, `k_proj_weight` $(16,10)$, `v_proj_weight` $(16,12)$
- (C) only an output projection
- (D) it raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Printed names in Section 15.4.

- (A) Packing needs equal dimensions.
- (B) Correct.
- (C), (D) No.

</details>

**Q42 (single).** Splitting width $E$ into $h$ heads changes the FLOPs of the projections by

- (A) a factor $h$
- (B) nothing; the cost is the same as one full-width head
- (C) a factor $1/h$
- (D) a factor $h^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) The projections are the same $E\times E$ matrices; heads only reshape.
- (B) Correct.

</details>

**Q43 (multiple — select all that apply).** What can multiple heads provide that one head cannot?

- (A) Several different attention patterns per position in one layer
- (B) Specialisation (e.g. local vs long-range relations)
- (C) More parameters
- (D) A weighted average over several distributions instead of one
- (E) Exact equivalence to a CNN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) The parameter count is the same.
- (E) No.

</details>

**Q44 (single).** `nn.MultiheadAttention`'s default layout is

- (A) batch-first
- (B) sequence-first $(L, N, E)$
- (C) channels-last
- (D) head-first

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `batch_first=False` by default, like the RNN layers.

- (A) Requires `batch_first=True`.
- (B) Correct.
- (C), (D) No.

</details>

**Q45 (single).** Our `MyMHA` matched `nn.MultiheadAttention` to $9\times10^{-8}$ after copying weights. Which copy was essential?

- (A) `in_proj_weight` into `qkv.weight` (and the biases), and `out_proj` into `out`
- (B) Only `out_proj`
- (C) No copying; same seed suffices
- (D) The LayerNorm weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B) The input projections define $q,k,v$.
- (C) Different modules initialise differently.
- (D) MHA has no LayerNorm.

</details>

**Q46 (multiple — select all that apply).** `add_bias_kv=True` in `nn.MultiheadAttention`

- (A) adds learned key and value vectors appended to the sequence
- (B) adds $2E$ parameters
- (C) gives each query an extra key it can always attend to
- (D) replaces the biases of the projections
- (E) is required for cross-attention

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct (Exercise 15.2 counts $+2E$). Such an always-available key also avoids fully masked rows.
- (D) The projection biases remain.
- (E) Not required.

</details>

---

## Part E — Positional information (Q47–Q58)

**Q47 (single).** Why do transformers need positional encodings for sequences?

- (A) Attention is permutation-equivariant and otherwise ignores order
- (B) To normalise the embeddings
- (C) To reduce the number of parameters
- (D) To mask padding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B), (C), (D) Other mechanisms do these.

</details>

**Q48 (single).** The norm of each sinusoidal encoding vector $\mathrm{PE}_p\in\mathbb R^{E}$ is

- (A) 1
- (B) $\sqrt{E/2}$
- (C) $p$
- (D) $E$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Each $(\sin,\cos)$ pair has norm 1; there are $E/2$ pairs (2.8284 for $E=16$).

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q49 (multiple — select all that apply).** Properties of sinusoidal encodings:

- (A) $\mathrm{PE}_{p+k}$ is a fixed linear (rotation) function of $\mathrm{PE}_p$ for each $k$
- (B) $\mathrm{PE}_p\cdot\mathrm{PE}_{p'}$ depends only on $p-p'$
- (C) They require training
- (D) They use geometrically spaced frequencies
- (E) They can be computed for positions longer than seen in training

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct (Exercise 15.5).
- (B) Correct: $\sum_i\cos((p-p')\omega_i)$.
- (C) They are fixed.
- (D) Correct: $\omega_i=10000^{-2i/E}$.
- (E) Correct (whether the model generalises is another matter).

</details>

**Q50 (single).** RoPE is applied to

- (A) token embeddings once, before the first layer
- (B) queries and keys inside every attention layer
- (C) values only
- (D) the output logits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is how absolute encodings are used.
- (B) Correct.
- (C) Never values.
- (D) No.

</details>

**Q51 (single).** With RoPE, the score $\langle R_mq,R_nk\rangle$ depends on

- (A) $m$ and $n$ separately
- (B) only $n-m$ (and $q,k$)
- (C) only $m+n$
- (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $R_m^\top R_n=R_{n-m}$. The scores for (3,1), (10,8), (100,98) were identical.

- (A) Absolute dependence cancels.
- (B) Correct.
- (C), (D) No.

</details>

**Q52 (multiple — select all that apply).** RoPE rotations

- (A) preserve vector norms
- (B) act on pairs of dimensions with different frequencies
- (C) make attention weights invariant to a global shift of all positions
- (D) are learned parameters
- (E) come in "interleaved" and "half-split" pairing conventions that are not weight-compatible

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct (orthogonal).
- (B) Correct.
- (C) Correct (Exercise 15.6).
- (D) They are fixed functions of position.
- (E) Correct.

</details>

**Q53 (single).** Learned absolute positional embeddings of size $(L_\text{max}, E)$

- (A) extrapolate to any length
- (B) cannot handle sequences longer than $L_\text{max}$ without modification
- (C) are relative
- (D) need no parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) There is no embedding for positions beyond the table.
- (B) Correct.
- (C) They are absolute.
- (D) They are $L_\text{max}E$ parameters.

</details>

**Q54 (single).** ALiBi encodes position by

- (A) adding a head-specific linear penalty $-m_h|i-j|$ to the scores
- (B) rotating queries
- (C) concatenating position indices
- (D) learned tables

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B) RoPE.
- (C) Not ALiBi.
- (D) ALiBi has no learned parameters.

</details>

**Q55 (multiple — select all that apply).** Good practice for fixed positional encodings in an `nn.Module`:

- (A) `register_buffer("pe", pe, persistent=False)`
- (B) store as an `nn.Parameter` with `requires_grad=True`
- (C) they move with `.to(device)` as a buffer
- (D) they need not be saved in the checkpoint
- (E) recompute them with Python loops at every forward pass

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) Correct ([Chapter 7](../chapters/07-nn-module.md)).
- (B) Makes them trainable — then they are learned embeddings.
- (E) Wasteful.

</details>

**Q56 (single).** Vaswani et al. multiply token embeddings by $\sqrt E$ before adding sinusoidal encodings because

- (A) otherwise small-variance embeddings would be swamped by encodings of norm $\sqrt{E/2}$
- (B) it is required by the softmax
- (C) to make them integers
- (D) to normalise them

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B), (C), (D) No.

</details>

**Q57 (single).** In Exercise 15.6, after shifting all positions by 17, the attention weights with learned absolute embeddings

- (A) were unchanged
- (B) changed
- (C) became uniform
- (D) became NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Absolute embeddings change the inputs themselves; only RoPE left the weights unchanged.

- (A) That was RoPE.
- (B) Correct.
- (C), (D) No.

</details>

**Q58 (multiple — select all that apply).** Which positional schemes are *relative*?

- (A) RoPE
- (B) ALiBi
- (C) T5 relative position buckets
- (D) Learned absolute embeddings (BERT, GPT-2)
- (E) Sinusoidal encodings added to embeddings

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct: the score depends on $i-j$.
- (D) Absolute.
- (E) Absolute (although relative offsets are linearly accessible).

</details>

---

## Part F — Transformer blocks (Q59–Q68)

**Q59 (single).** A pre-LN encoder block computes

- (A) $x\leftarrow\mathrm{LN}(x+\mathrm{SA}(x))$, then $x\leftarrow\mathrm{LN}(x+\mathrm{FFN}(x))$
- (B) $x\leftarrow x+\mathrm{SA}(\mathrm{LN}(x))$, then $x\leftarrow x+\mathrm{FFN}(\mathrm{LN}(x))$
- (C) $x\leftarrow\mathrm{SA}(x)+\mathrm{FFN}(x)$
- (D) $x\leftarrow\mathrm{LN}(\mathrm{SA}(\mathrm{FFN}(x)))$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Post-LN.
- (B) Correct.
- (C) Parallel blocks (as in some models) still have norms and residuals.
- (D) No residuals.

</details>

**Q60 (multiple — select all that apply).** Why is pre-LN usually easier to train than post-LN?

- (A) The residual stream is an identity path, as in pre-activation ResNets
- (B) Gradients at initialisation are more uniform across depth
- (C) It needs less (or no) learning-rate warm-up
- (D) It has fewer parameters
- (E) It removes the need for attention

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct (Xiong et al., 2020; Exercise 15.7).
- (D) Same parameters (plus one final norm).
- (E) No.

</details>

**Q61 (single).** Which `nn.TransformerEncoderLayer` argument selects pre-LN?

- (A) `pre_norm=True`
- (B) `norm_first=True`
- (C) `layer_norm_eps=0`
- (D) `batch_first=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No such argument.
- (B) Correct.
- (C) Changes the epsilon.
- (D) Changes the layout.

</details>

**Q62 (single).** The encoder block of Section 15.6 ($E=16$, FFN width 64) has 3,280 parameters. How do they split?

- (A) attention 1,088, FFN 2,128, norms 64
- (B) attention 2,128, FFN 1,088, norms 64
- (C) attention 1,024, FFN 2,048, norms 208
- (D) all in attention

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Attention $4E^2+4E=1088$; FFN $2E\cdot64+64+16=2128$; two LayerNorms $4E=64$.

- (A) Correct.
- (B) Swapped.
- (C) Forgets biases.
- (D) No.

</details>

**Q63 (multiple — select all that apply).** A transformer decoder block (encoder–decoder model) contains

- (A) causal self-attention
- (B) cross-attention to the encoder output
- (C) a position-wise FFN
- (D) a recurrent cell
- (E) residual connections and normalisation around each sub-layer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct.
- (D) No recurrence.

</details>

**Q64 (single).** In `nn.TransformerDecoderLayer`, the cross-attention submodule is named

- (A) `cross_attn`
- (B) `multihead_attn`
- (C) `enc_attn`
- (D) `attn2`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Printed in Section 15.6.

- (A), (C), (D) Not PyTorch's names.
- (B) Correct.

</details>

**Q65 (single).** The FFN in a transformer block is "position-wise", meaning

- (A) it mixes positions
- (B) the same MLP is applied independently at every position
- (C) it uses positional encodings
- (D) it has a different MLP for every position

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Only attention mixes positions.

- (A) That is attention's job.
- (B) Correct.
- (C) No.
- (D) Weights are shared across positions.

</details>

**Q66 (multiple — select all that apply).** Which FFN activations are used in well-known transformers?

- (A) ReLU (original transformer)
- (B) GELU (BERT, GPT-2, ViT)
- (C) SwiGLU (LLaMA)
- (D) Softmax
- (E) Sigmoid only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct.
- (D) Softmax is in attention, not the FFN.
- (E) Gated variants use sigmoid-like gates, but not "sigmoid only".

</details>

**Q67 (single).** In Section 15.6, editing target positions 3–4 left decoder outputs at positions 0–2 unchanged. This verifies

- (A) the cross-attention
- (B) the causal `tgt_mask`
- (C) the padding mask
- (D) LayerNorm

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The memory was unchanged.
- (B) Correct.
- (C) No padding was used.
- (D) LayerNorm is per position and cannot leak.

</details>

**Q68 (single).** A decoder-only language model is essentially

- (A) a stack of encoder blocks with a causal mask
- (B) a stack of decoder blocks with cross-attention to nothing
- (C) an RNN
- (D) a CNN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Self-attention + FFN with a causal mask ([Chapter 16](../chapters/16-language-models.md)).

- (A) Correct.
- (B) Cross-attention is removed altogether.
- (C), (D) No.

</details>

---

## Part G — `F.scaled_dot_product_attention` and `nn.Transformer` (Q69–Q80)

**Q69 (multiple — select all that apply).** Which backends can `F.scaled_dot_product_attention` dispatch to?

- (A) FlashAttention
- (B) Memory-efficient attention
- (C) cuDNN attention
- (D) The math reference implementation
- (E) An RNN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** `SDPBackend` lists them; `sdpa_kernel` restricts the choice.

- (E) No.

</details>

**Q70 (single).** The key idea that lets flash attention use $O(L)$ memory is

- (A) low-rank approximation
- (B) tiling with an online softmax (running max and normaliser), never storing the $L\times L$ matrix
- (C) dropping small weights
- (D) fp8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 15.11 implements it; the result is exact.

- (A), (C) Approximations, not flash attention.
- (B) Correct.
- (D) Precision is orthogonal.

</details>

**Q71 (single).** You call `F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)` inside a module after `model.eval()`. What happens?

- (A) No dropout, because the model is in eval mode
- (B) Dropout is still applied; the function does not know about training mode
- (C) An error
- (D) Dropout of 0.05

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Pass `dropout_p=self.p if self.training else 0.0` (two calls differed in Section 15.7).

- (A) Functional calls have no mode.
- (B) Correct.
- (C), (D) No.

</details>

**Q72 (multiple — select all that apply).** `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)`

- (A) restricts dispatch to the math backend inside the context
- (B) is useful for debugging and benchmarking
- (C) changes results beyond round-off
- (D) is a context manager
- (E) permanently changes the default backend

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) Results agree to round-off.
- (E) Only inside the `with` block.

</details>

**Q73 (single).** For $L_q<L_k$ (e.g. decoding with a KV cache), `is_causal=True` aligns the causal mask

- (A) to the bottom-right (correct for cached decoding)
- (B) to the top-left, so query $i$ sees keys $\le i$ — usually wrong for cached decoding
- (C) randomly
- (D) it raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Use `torch.nn.attention.bias.causal_lower_right` or no mask for a single new query.

- (A) The opposite.
- (B) Correct.
- (C), (D) No.

</details>

**Q74 (multiple — select all that apply).** `nn.TransformerEncoder(layer, num_layers=6)` creates layers that

- (A) can be modified (e.g. frozen or re-initialised) individually without affecting the other layers
- (B) are deep copies with independent weights
- (C) share only attention weights
- (D) are uninitialised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.** "layers share weights? False" and parameters $=2\times$ one layer.

- (A) Correct: a consequence of (B); weight sharing across layers (as in ALBERT) must be implemented by hand.
- (B) Correct.
- (C), (D) No.

</details>

**Q75 (multiple — select all that apply).** What does `nn.Transformer` **not** provide?

- (A) Token embeddings
- (B) Positional encodings
- (C) The output projection to a vocabulary
- (D) The causal `tgt_mask` (you must pass it)
- (E) Cross-attention in the decoder

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) It does provide cross-attention.

</details>

**Q76 (single).** Default values of `nn.TransformerEncoderLayer`: which list is right?

- (A) `batch_first=True`, `dropout=0.0`, `norm_first=True`
- (B) `batch_first=False`, `dropout=0.1`, `norm_first=False`, `dim_feedforward=2048`, `activation=relu`
- (C) `batch_first=False`, `dropout=0.5`, `norm_first=True`
- (D) `batch_first=True`, `dim_feedforward=4*d_model`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Not the defaults.
- (B) Correct.

</details>

**Q77 (single).** In eval mode with a `src_key_padding_mask`, `nn.TransformerEncoder` may take a fast path that

- (A) returns zeros at padded output positions (nested tensors skip the padding)
- (B) ignores the mask
- (C) returns NaN at all positions
- (D) is slower than the normal path

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Set `enable_nested_tensor=False` for identical behaviour in train and eval; never use pad outputs.

- (A) Correct.
- (B) The mask is used to build the nested tensor.
- (C) No.
- (D) It is faster.

</details>

**Q78 (multiple — select all that apply).** With `norm_first=True`, you should usually

- (A) add a final LayerNorm after the last layer (`norm=` in `nn.TransformerEncoder`)
- (B) remove all LayerNorms
- (C) note that `nn.Transformer` already adds final norms to both stacks
- (D) use `batch_first=True` for clarity
- (E) disable residual connections

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: the residual stream is otherwise never normalised at the output.
- (B) No.
- (C) Correct.
- (D) Correct, a good habit.
- (E) No.

</details>

**Q79 (single).** Filling padded positions with huge random values did not change valid encoder outputs in Section 15.8. Why?

- (A) LayerNorm removed them
- (B) The key-padding mask prevents any query from attending to pad keys, and the FFN is position-wise
- (C) The values were clipped
- (D) Dropout removed them

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) LayerNorm is per position; it cannot remove cross-position influence.
- (B) Correct.
- (C), (D) No clipping, dropout was 0.

</details>

**Q80 (single).** With `need_weights=True` (the default), `nn.MultiheadAttention`

- (A) may not use the fastest fused kernels
- (B) always uses FlashAttention
- (C) returns `None`
- (D) disables masking

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Fused kernels do not materialise weights.

- (A) Correct.
- (B), (C), (D) No.

</details>

---

## Part H — Training transformers (Q81–Q88)

**Q81 (multiple — select all that apply).** Which parameters are usually excluded from weight decay?

- (A) Biases
- (B) LayerNorm gains and biases
- (C) Attention projection matrices
- (D) Often embeddings and positional parameters
- (E) FFN weight matrices

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct (Exercise 15.12).
- (C), (E) Weight matrices are decayed.

</details>

**Q82 (single).** The original transformer learning rate $E^{-0.5}\min(t^{-0.5},t\,t_w^{-1.5})$ peaks at

- (A) $t=1$
- (B) $t=t_w$ with value $(E\,t_w)^{-0.5}$
- (C) $t=2t_w$
- (D) never; it increases forever

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $6.988\times10^{-4}$ for $E=512,t_w=4000$ (Exercise 15.4).

- (A) Tiny at $t=1$.
- (B) Correct.
- (C) Already decaying.
- (D) It decays as $t^{-0.5}$ after warm-up.

</details>

**Q83 (single).** Why warm up the learning rate?

- (A) To save memory
- (B) Early Adam second-moment estimates are poor and early (post-LN) gradients can be large; small initial steps avoid destabilising the model
- (C) To increase the batch size
- (D) It is required by `LambdaLR`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q84 (multiple — select all that apply).** In the reversal example of Section 15.9, which choices are part of the training recipe?

- (A) AdamW with betas (0.9, 0.98)
- (B) Warm-up followed by cosine decay via `LambdaLR`
- (C) Gradient clipping at norm 1
- (D) Label smoothing 0.05
- (E) Teacher forcing with right-shifted targets

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.** All are in the code.

</details>

**Q85 (single).** Why did the transformer solve 7-digit reversal more easily than the GRU encoder–decoder of Chapter 14?

- (A) It has no positional encoding
- (B) Each output position can attend directly to the corresponding input position, removing the fixed-size bottleneck
- (C) It uses fewer parameters
- (D) It does not use teacher forcing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It does use learned positions — essential for reversal.
- (B) Correct.
- (C) Not the reason.
- (D) It does use teacher forcing.

</details>

**Q86 (single).** In `LambdaLR(opt, f)`, the step counter passed to `f` at construction is

- (A) 1
- (B) 0
- (C) the warm-up length
- (D) random

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Hence `s + 1` in the Noam schedule to avoid $0^{-0.5}$.

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q87 (multiple — select all that apply).** Common transformer initialisation practices:

- (A) Normal with std 0.02 for linear and embedding weights (GPT-2)
- (B) Scaling residual-branch output projections by $1/\sqrt{2L}$
- (C) Zero-initialising all weights
- (D) Small (zero) initial positional embeddings plus noise, e.g. std 0.02
- (E) Initialising LayerNorm gains to 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) Correct.
- (C) All-zero weights make heads identical and stall learning.

</details>

**Q88 (single).** Label smoothing $\varepsilon$ in `F.cross_entropy(..., label_smoothing=eps)`

- (A) replaces the one-hot target by $(1-\varepsilon)$ on the true class plus $\varepsilon/K$ spread over all $K$ classes
- (B) adds noise to the inputs
- (C) removes the softmax
- (D) changes the learning rate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** It discourages over-confident logits ([Chapter 11](../chapters/11-init-norm-regularization.md)).

- (A) Correct.
- (B), (C), (D) No.

</details>

---

## Part I — Cost and efficient variants (Q89–Q95)

**Q89 (single).** Self-attention dominates the FLOPs of a transformer layer roughly when

- (A) $L\gtrsim E$
- (B) $L<10$
- (C) always
- (D) never

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Attention $O(L^2E)$ vs projections/FFN $O(LE^2)$.

- (A) Correct.
- (B) For short sequences the FFN dominates.
- (C), (D) Depends on $L/E$.

</details>

**Q90 (multiple — select all that apply).** Grouped-query attention (GQA)

- (A) uses fewer key/value heads than query heads
- (B) shrinks the KV cache by $H_{kv}/H_q$
- (C) is supported in `F.scaled_dot_product_attention` via `enable_gqa=True`
- (D) is equivalent to repeating KV heads with `repeat_interleave`
- (E) is exact softmax attention with the full number of KV heads

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct (Section 15.10).
- (E) It is a different model with shared KV heads.

</details>

**Q91 (single).** For GQA with 8 query heads and 2 KV heads, query head 5 uses KV head

- (A) 0
- (B) 1
- (C) 5
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With `repeat_interleave(4)`, heads 0–3 → KV 0, heads 4–7 → KV 1.

- (A) KV head 0 serves query heads 0–3.
- (B) Correct. (With `repeat` instead of `repeat_interleave`, head $i$ would map to KV head $i \bmod 2$ — not the convention used by `enable_gqa`.)
- (C) There are only two KV heads (indices 0 and 1).
- (D) Out of range.

</details>

**Q92 (single).** Linear attention with feature map $\phi$ achieves $O(L)$ cost by

- (A) computing $\phi(Q)\big(\phi(K)^\top V\big)$ instead of $(\phi(Q)\phi(K)^\top)V$
- (B) sampling keys
- (C) quantisation
- (D) using fewer heads

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Associativity; the causal version uses cumulative sums (Exercise 15.10).

- (A) Correct.
- (B), (C), (D) Other techniques.

</details>

**Q93 (multiple — select all that apply).** Which statements about causal linear attention are true?

- (A) It is an RNN whose state is a $d\times d_v$ matrix
- (B) It equals softmax attention exactly
- (C) It can be computed with `cumsum`
- (D) Its recall of specific tokens is usually weaker than softmax attention
- (E) It needs the $L\times L$ matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) Correct.
- (B) It approximates (changes) the kernel.
- (E) Avoiding it is the point.

</details>

**Q94 (single).** In the online softmax, when a new block raises the running maximum from $m$ to $m'$, the accumulated sums are multiplied by

- (A) $e^{m'-m}$
- (B) $e^{m-m'}$
- (C) $m/m'$
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Old terms were $e^{s-m}$; they must become $e^{s-m'}=e^{s-m}e^{m-m'}$.

- (A) Inverted.
- (B) Correct.
- (C), (D) No.

</details>

**Q95 (multiple — select all that apply).** FlexAttention (`torch.nn.attention.flex_attention`)

- (A) lets you express score modifications and masks as small Python functions
- (B) generates fused kernels with `torch.compile`
- (C) supports block-sparse masks such as sliding windows via `create_block_mask`
- (D) is an RNN
- (E) is mainly aimed at GPUs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C), (E) Correct.
- (D) No.

</details>

---

## Part J — Transformers beyond text (Q96–Q100)

**Q96 (single).** ViT's patch embedding with patch size $P$ is equivalent to

- (A) `nn.Conv2d(C, E, kernel_size=P, stride=P)`
- (B) `nn.Conv2d(C, E, kernel_size=3, padding=1)`
- (C) a max-pool
- (D) an RNN over pixels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Verified against a linear map on `unfold`ed patches.

- (A) Correct.
- (B) Overlapping, no downsampling.
- (C), (D) No.

</details>

**Q97 (multiple — select all that apply).** How many tokens does a ViT with $24\times24$ inputs, $4\times4$ patches and a `[CLS]` token process?

- (A) 36
- (B) 37
- (C) 576
- (D) $(24/4)^2+1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** $(24/4)^2=36$ patches plus one `[CLS]`.

- (A) Forgets `[CLS]`.
- (B) Correct.
- (C) Pixels.
- (D) Correct: the same count as a formula.

</details>

**Q98 (multiple — select all that apply).** Why do ViTs typically need more data or augmentation than CNNs?

- (A) They lack the locality bias of convolutions
- (B) They lack built-in translation equivariance beyond the patch grid
- (C) They cannot be trained with AdamW
- (D) Their inductive biases are weaker, so more must be learned from data
- (E) They have no parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) AdamW is standard for ViTs.
- (E) No.

</details>

**Q99 (single).** A transformer encoder without positional encodings followed by mean pooling is

- (A) order-sensitive
- (B) permutation-invariant, suitable for sets of particles
- (C) translation-invariant only
- (D) rotation-invariant in 3D

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Verified in Section 15.11.

- (A) No.
- (B) Correct.
- (C) Permutation is the relevant symmetry.
- (D) Rotation invariance requires invariant inputs (distances) or equivariant layers.

</details>

**Q100 (multiple — select all that apply).** For learning a pairwise energy on a set of particles, which statements are correct?

- (A) Attention models pairwise interactions directly through query–key scores
- (B) DeepSets must encode pairwise geometry through a sum of per-particle embeddings
- (C) Forces can be obtained with `torch.autograd.grad` of the predicted energy
- (D) Both models are permutation-invariant
- (E) Positional encodings by particle index are essential

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct (Worked example 15.12.2).
- (E) Index-based positions would break permutation invariance; particle order is arbitrary.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can build, debug and optimise transformers from scratch and use PyTorch's attention APIs without mask bugs. |
| 75–89 | Solid: revisit the parts where you lost points and redo the related exercises. |
| 60–74 | Working knowledge: re-read Sections 15.2–15.5 and 15.8 (masks and positional encodings cause most bugs). |
| below 60 | Start again from Section 15.1 with a Python session open next to the text. |
