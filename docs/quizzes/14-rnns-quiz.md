# Chapter 14 quiz — Recurrent networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 14](../chapters/14-rnns.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options — select all of them. Try each question before opening the answer; the explanations discuss every option. Shapes and outputs claimed in the answers were checked with PyTorch 2.x on CPU.

---

## Part A — Recurrence basics (Q1–Q8)

**Q1 (single).** The update computed by `nn.RNN` (default `nonlinearity`) is

- (A) $h_t=\sigma(W_{ih}x_t+W_{hh}h_{t-1}+b)$
- (B) $h_t=\tanh(W_{ih}x_t+b_{ih}+W_{hh}h_{t-1}+b_{hh})$
- (C) $h_t=\mathrm{ReLU}(W_{hh}h_{t-1})+x_t$
- (D) $h_t=\tanh(W_{ih}x_t)\odot h_{t-1}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The default non-linearity is tanh, not the sigmoid, and PyTorch keeps two bias vectors.
- (B) Correct, with two biases kept for cuDNN compatibility.
- (C) Not the Elman recurrence; `nonlinearity="relu"` would apply ReLU to the whole affine sum.
- (D) A multiplicative update is not what `nn.RNN` computes.

</details>

**Q2 (multiple — select all that apply).** Why share the same weights across time steps?

- (A) The same dynamics apply at every step (stationarity)
- (B) The model then accepts sequences of any length
- (C) It makes BPTT unnecessary
- (D) The parameter count is independent of sequence length
- (E) It guarantees that gradients never vanish

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the time-domain analogue of convolution's weight sharing.
- (B) Correct.
- (C) Gradients still flow back through all the shared applications (BPTT).
- (D) Correct.
- (E) Weight sharing is exactly what makes the Jacobian product a matrix *power*, which can vanish or explode.

</details>

**Q3 (single).** For a single-layer, unidirectional `nn.RNN` on an unpadded batch, which statement holds?

- (A) `h_n[0]` equals `output[-1]` (sequence-first layout)
- (B) `h_n` equals `output.mean(0)`
- (C) `h_n` equals `output[0]`
- (D) `h_n` is unrelated to `output`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Section 14.1 printed `True` for this check.

- (A) Correct: `h_n` is the state after the last step, which is the last output.
- (B) No pooling is involved.
- (C) `output[0]` is the state after the first step.
- (D) They share the last step.

</details>

**Q4 (multiple — select all that apply).** How many bias vectors does `nn.RNN(4, 5)` hold, and why?

- (A) One, shape (5,)
- (B) Two, `bias_ih_l0` and `bias_hh_l0`, for cuDNN compatibility; only their sum matters
- (C) Two, and only their sum $b_{ih}+b_{hh}$ affects the output
- (D) None by default

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) PyTorch stores two.
- (B) Correct; mathematically redundant, kept to match the cuDNN formulation.
- (C) Correct: the two vectors always appear added together, so only the sum matters.
- (D) `bias=True` is the default.

</details>

**Q5 (multiple — select all that apply).** Which tasks are naturally many-to-one?

- (A) Classifying the sentiment of a review
- (B) Predicting a material property from a spectrum read as a sequence
- (C) Tagging each word with its part of speech
- (D) Translating a sentence
- (E) Detecting whether a sensor trace contains a fault

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Correct: one label per sequence.
- (B) Correct.
- (C) Many-to-many aligned (one label per position).
- (D) Many-to-many unaligned (seq2seq).
- (E) Correct: one label per trace.

</details>

**Q6 (single).** A physicist's description of an RNN is

- (A) a linear time-invariant filter
- (B) a discrete-time nonlinear dynamical system driven by inputs, $h_t=F(h_{t-1},x_t)$
- (C) a Markov chain over discrete states
- (D) a Fourier series

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The tanh makes it nonlinear (a linear RNN would be an LTI filter).
- (B) Correct; training difficulties are statements about its Jacobians.
- (C) The state is continuous and deterministic.
- (D) No.

</details>

**Q7 (single).** What does `nn.RNN(3, 5)` return for an input of shape `(6, 3)` (unbatched)?

- (A) An error
- (B) `output` of shape `(6, 5)` and `h_n` of shape `(1, 5)`
- (C) `output` of shape `(1, 6, 5)` and `h_n` of shape `(1, 1, 5)`
- (D) `output` of shape `(6, 1, 5)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Unbatched inputs $(L, I)$ give $(L, H)$ outputs and $h_n$ of shape $(D\cdot\text{layers}, H)$ (the GRU example in Section 14.2 printed `(7, 20) (1, 20)`).

- (A) Unbatched input is supported in PyTorch 2.x.
- (B) Correct.
- (C), (D) The batch dimension is not re-inserted.

</details>

**Q8 (multiple — select all that apply).** Compared with a CNN over time, an RNN

- (A) processes time steps sequentially during training
- (B) has an (in principle) unbounded receptive field into the past
- (C) needs constant memory per step at inference in streaming mode
- (D) is trivially parallel over time
- (E) shares parameters over time

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: step $t$ needs $h_{t-1}$.
- (B) Correct, although in practice memory is limited by vanishing gradients.
- (C) Correct: only $h_t$ (and $c_t$) is kept.
- (D) That is the CNN's and transformer's advantage.
- (E) Correct.

</details>

---

## Part B — The recurrent-layer API (Q9–Q22)

**Q9 (single).** Default input layout of `nn.LSTM`?

- (A) $(N, L, I)$
- (B) $(L, N, I)$
- (C) $(N, I, L)$
- (D) $(I, L, N)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `batch_first=False` is the default.

- (A) Requires `batch_first=True`.
- (B) Correct.
- (C) That is the Conv1d layout.
- (D) Not used.

</details>

**Q10 (single).** With `batch_first=True`, what is the shape of `h_n` for `nn.GRU(10, 20, num_layers=2)` and a batch of 3?

- (A) `(3, 2, 20)`
- (B) `(2, 3, 20)`
- (C) `(3, 20)`
- (D) `(2, 20)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Hidden states are always $(D\cdot\text{layers}, N, H)$, regardless of `batch_first`.

- (A) The tempting but wrong batch-first layout.
- (B) Correct.
- (C) Missing the layer dimension.
- (D) Missing the batch dimension.

</details>

**Q11 (multiple — select all that apply).** Number of parameters of `nn.LSTM(10, 20)`?

- (A) 640
- (B) 1,920
- (C) 2,560
- (D) $4\cdot20\cdot(10+20+2)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.** $4H(I+H+2)=80\cdot32=2560$.

- (A) The `nn.RNN` count.
- (B) The `nn.GRU` count.
- (C) Correct.
- (D) Correct: the formula $4H(I+H+2)$ evaluated, which equals 2,560.

</details>

**Q12 (multiple — select all that apply).** For `lstm = nn.LSTM(10, 20, num_layers=2, batch_first=True, bidirectional=True)` and input `(3, 7, 10)`:

- (A) `output` has shape `(3, 7, 40)`
- (B) `h_n` has shape `(4, 3, 20)`
- (C) `lstm.weight_ih_l1` has shape `(80, 40)`
- (D) `lstm.weight_ih_l0` has shape `(80, 10)`
- (E) `c_n` has shape `(3, 4, 20)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: $D\cdot H=40$ features.
- (B) Correct: $2\cdot2=4$ layer-directions.
- (C) Correct: layer 1's input is $2H=40$ and 4 gates give $4H=80$ rows.
- (D) Correct.
- (E) `c_n` has the same layout as `h_n`: `(4, 3, 20)`.

</details>

**Q13 (single).** What does `nn.LSTM(10, 20, proj_size=8)` return as `h_n` and `c_n` shapes for batch 3?

- (A) `(1, 3, 8)` and `(1, 3, 8)`
- (B) `(1, 3, 8)` and `(1, 3, 20)`
- (C) `(1, 3, 20)` and `(1, 3, 8)`
- (D) `(1, 3, 20)` and `(1, 3, 20)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The projection applies to $h$ only; the cell keeps the full hidden size.

- (A) The cell is not projected.
- (B) Correct (printed in Section 14.2).
- (C) Reversed.
- (D) Ignores the projection.

</details>

**Q14 (single).** `nn.LSTM(10, 20, num_layers=1, dropout=0.5)`:

- (A) applies dropout to the outputs
- (B) applies dropout on recurrent connections
- (C) does nothing with the dropout and emits a warning
- (D) raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The `dropout` argument applies between stacked layers only.

- (A) Not for the last (only) layer.
- (B) PyTorch's built-in dropout is never on recurrent connections (variational dropout must be implemented by hand).
- (C) Correct.
- (D) It is only a warning.

</details>

**Q15 (multiple — select all that apply).** Which parameter names exist in `nn.GRU(3, 4, bidirectional=True)`?

- (A) `weight_ih_l0`
- (B) `weight_hh_l0_reverse`
- (C) `bias_ih_l0_reverse`
- (D) `weight_hr_l0`
- (E) `weight_ih_l1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct: forward and `_reverse` weights and biases for layer 0.
- (D) `weight_hr` is the LSTM projection, only with `proj_size>0`.
- (E) There is only one layer.

</details>

**Q16 (single).** An LSTM is called as `out, h = lstm(x, h0)` with `h0` a single tensor. What happens?

- (A) It works; `c0` defaults to zeros
- (B) An error, because the LSTM expects a tuple `(h0, c0)`
- (C) `h0` is used as `c0`
- (D) `h0` is ignored

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The LSTM's state is the tuple $(h, c)$, both for input and output. With a single tensor of shape $(1, N, H)$, PyTorch 2.x tries to read `hx[1]` as the cell state and raises a cryptic `IndexError: index 1 is out of bounds for dimension 0 with size 1` — worth recognising.

- (A) There is no partial default; pass both or neither.
- (B) Correct.
- (C), (D) No silent reinterpretation.

</details>

**Q17 (single).** The stacked gate order in an LSTM's `weight_ih_l0` is

- (A) i, f, g, o
- (B) i, f, o, g
- (C) f, i, o, g
- (D) g, i, f, o

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: input, forget, cell candidate, output.
- (B) Some other libraries order differently; PyTorch uses i, f, g, o.
- (C), (D) Not PyTorch's ordering.

</details>

**Q18 (multiple — select all that apply).** You pass `h0` of shape `(N, H)` to a batched single-layer GRU. Which statements are true?

- (A) It raises an error about the hidden size/shape
- (B) The correct shape is `(1, N, H)`
- (C) PyTorch broadcasts it automatically
- (D) `h0.unsqueeze(0)` fixes it
- (E) It works only with `batch_first=True`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: a 2D `h0` with a 3D batched input is rejected.
- (B) Correct.
- (C) No broadcasting of hidden states.
- (D) Correct.
- (E) `batch_first` does not change the hidden-state layout.

</details>

**Q19 (single).** For `nn.GRU(I, H)`, `weight_hh_l0` has shape

- (A) $(H, H)$
- (B) $(3H, H)$
- (C) $(4H, H)$
- (D) $(3H, I)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Three gate blocks (r, z, n) stacked.

- (A) That is `nn.RNN`.
- (B) Correct.
- (C) That is the LSTM.
- (D) That is `weight_ih_l0`.

</details>

**Q20 (single).** Why might you call `rnn.flatten_parameters()`?

- (A) To reduce the number of parameters
- (B) To re-pack the weights into one contiguous chunk for cuDNN after they were moved or replaced, avoiding a warning and a slow path
- (C) To convert the RNN to a linear layer
- (D) To freeze the weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The count does not change.
- (B) Correct; relevant on GPU (e.g. after `DataParallel` replication or weight re-parametrisation).
- (C) No.
- (D) Freezing is `requires_grad_(False)`.

</details>

**Q21 (multiple — select all that apply).** Which formulas give single-layer, single-direction parameter counts (with biases)?

- (A) RNN: $H(I+H+2)$
- (B) GRU: $3H(I+H+2)$
- (C) LSTM: $4H(I+H+2)$
- (D) LSTM: $4H(I+H+1)$
- (E) GRU: $3H(I+H)+H$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct (Exercise 14.1 verifies them).
- (D) Counts one bias vector instead of two.
- (E) Each of the three gates has two bias vectors: $6H$ biases, not $H$.

</details>

**Q22 (multiple — select all that apply).** If you omit `h_0`, the initial hidden state is

- (A) random
- (B) zeros
- (C) learned automatically
- (D) the same as passing `torch.zeros(D * num_layers, N, H)` explicitly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.**

- (A) No randomness is involved.
- (B) Correct.
- (C) A learned initial state must be implemented as your own `nn.Parameter`, expanded to the batch.
- (D) Correct: an explicit zero state gives identical results.

</details>

---

## Part C — BPTT, vanishing and exploding gradients (Q23–Q33)

**Q23 (single).** The Jacobian $\partial h_s/\partial h_{s-1}$ of `nn.RNN` (tanh) is

- (A) $W_{hh}$
- (B) $\mathrm{diag}(1-h_s^2)\,W_{hh}$
- (C) $\mathrm{diag}(h_s)\,W_{ih}$
- (D) the identity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $h_s=\tanh(a_s)$ with $a_s=W_{hh}h_{s-1}+\dots$; chain rule gives $\tanh'(a_s)W_{hh}=\mathrm{diag}(1-h_s^2)W_{hh}$.

- (A) Forgets the tanh derivative.
- (B) Correct.
- (C) $W_{ih}$ multiplies $x$, not $h$.
- (D) Only for an identity-like residual recurrence.

</details>

**Q24 (single).** In Section 14.3 with spectral radius $\rho=0.5$, the gradient of $h_T$ with respect to an input 59 steps earlier was

- (A) about 1
- (B) exactly 0.0 in float32 (underflow)
- (C) larger than at distance 0
- (D) NaN

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It was $2.4\times10^{-12}$ at distance 30 and underflowed to 0.0 at 59.

- (A) The decay is exponential.
- (B) Correct.
- (C) That happened for $\rho=3$.
- (D) No NaN arises; the values simply underflow.

</details>

**Q25 (multiple — select all that apply).** Which statements about exploding gradients are true?

- (A) They occur when Jacobian products grow exponentially with the time distance
- (B) Gradient-norm clipping controls their effect on the update size
- (C) The tanh keeps the forward activations bounded even when backward gradients explode in its linear regime
- (D) They are impossible with tanh RNNs
- (E) Loss spikes and NaNs are typical symptoms

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct: forward values stay in $(-1,1)$, but in the unsaturated regime $\tanh'\approx1$ and products of large $W_{hh}$ grow (the $\rho=3$ row grew to $5.7\times10^5$).
- (D) Section 14.3 showed growth with $\rho=3$.
- (E) Correct.

</details>

**Q26 (multiple — select all that apply).** `total = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` returns

- (A) the norm after clipping (≤ 1.0)
- (B) the total gradient norm *before* clipping
- (C) the clipping factor
- (D) a tensor that is worth logging to monitor gradient health

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** Useful for logging gradient health.

- (A) The post-clipping norm is at most `max_norm` but is not what is returned.
- (B) Correct (Exercise 14.6).
- (C) Not returned.
- (D) Correct: logging the pre-clipping norm reveals explosions and how often clipping is active.

</details>

**Q27 (single).** Where must `clip_grad_norm_` be called?

- (A) Before `loss.backward()`
- (B) After `loss.backward()` and before `optimizer.step()`
- (C) After `optimizer.step()`
- (D) Before `optimizer.zero_grad()` at the start of the loop, on the previous gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) There are no gradients yet.
- (B) Correct.
- (C) Too late: the step already used the unclipped gradients.
- (D) Clipping stale gradients that are then zeroed does nothing useful.

</details>

**Q28 (multiple — select all that apply).** Which remedies target *vanishing* gradients in recurrent models?

- (A) Gated units (LSTM, GRU)
- (B) Orthogonal initialisation of $W_{hh}$
- (C) Forget-gate bias initialised to 1
- (D) Gradient clipping
- (E) Identity-initialised ReLU RNNs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: additive, gated memory paths.
- (B) Correct: singular values 1 at initialisation.
- (C) Correct: start by remembering.
- (D) Clipping only shrinks large gradients; it cannot enlarge vanishing ones.
- (E) Correct (Le et al., 2015).

</details>

**Q29 (single).** Clipping by global norm changes the gradient's

- (A) direction only
- (B) magnitude only, preserving direction
- (C) both
- (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** All gradients are scaled by the same factor `max_norm / total` (cosine 1 in Exercise 14.6).

- (A) The direction is preserved.
- (B) Correct.
- (C) Only per-element clipping (`clip_grad_value_`) changes the direction.
- (D) It changes the magnitude when the norm exceeds the threshold.

</details>

**Q30 (single).** An RNN unrolled over $T$ steps for BPTT is equivalent to

- (A) a 1-layer network
- (B) a $T$-layer deep network with tied weights
- (C) a convolution with kernel size $T$
- (D) a random-feature model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Depth grows with $T$.
- (B) Correct.
- (C) Only for a linear RNN would there be a convolutional equivalent (with an infinite impulse response).
- (D) No.

</details>

**Q31 (multiple — select all that apply).** Which quantities control whether gradients vanish in a vanilla tanh RNN?

- (A) The spectral radius / singular values of $W_{hh}$
- (B) How saturated the hidden units are ($1-h^2$)
- (C) The sequence distance between input and loss
- (D) The batch size
- (E) The learning rate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: saturated units multiply by small $1-h^2$.
- (C) Correct: the exponent of the decay.
- (D) Batch size changes the noise, not the Jacobian products.
- (E) The learning rate scales updates, not the gradient's dependence on distance.

</details>

**Q32 (single).** In terms of dynamical systems, the long-term growth rate of $\|\prod_s\partial h_s/\partial h_{s-1}\|$ is governed by

- (A) the largest Lyapunov exponent of the driven map
- (B) the entropy of the data
- (C) the Reynolds number
- (D) the number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** BPTT propagates tangent vectors backwards; their exponential growth or decay rate is a Lyapunov exponent.

- (A) Correct.
- (B), (C), (D) Not the relevant quantity.

</details>

**Q33 (single).** Which code snippet clips correctly?

```python
# no-check
# (1)
loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
# (2)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); loss.backward(); opt.step()
# (3)
loss.backward(); opt.step(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

- (A) (1)
- (B) (2)
- (C) (3)
- (D) all three

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B) Clips the previous (or no) gradients, then computes new unclipped ones.
- (C) Clips after the update; useless.
- (D) Only (1) is right.

</details>

---

## Part D — LSTM (Q34–Q44)

**Q34 (single).** The LSTM cell update is

- (A) $c_t=f_t\odot c_{t-1}+i_t\odot g_t$
- (B) $c_t=\tanh(W c_{t-1})$
- (C) $c_t=o_t\odot c_{t-1}$
- (D) $c_t=i_t\odot c_{t-1}+f_t\odot g_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: forget part of the old cell, add the gated candidate.
- (B) No matrix acts on $c$ directly.
- (C) The output gate acts on $\tanh(c_t)$ to form $h_t$.
- (D) The roles of $i$ and $f$ are swapped.

</details>

**Q35 (single).** Why does the LSTM mitigate vanishing gradients?

- (A) It uses ReLU
- (B) $\partial c_t/\partial c_{t-1}$ contains $\mathrm{diag}(f_t)$, which stays near the identity when the forget gate is near 1
- (C) It has more parameters
- (D) It normalises the hidden state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The "constant error carousel".

- (A) LSTMs use sigmoid and tanh.
- (B) Correct.
- (C) Parameters alone do not fix gradient flow.
- (D) There is no normalisation in a standard LSTM.

</details>

**Q36 (multiple — select all that apply).** Which nonlinearities appear in PyTorch's LSTM?

- (A) Sigmoid for i, f, o
- (B) tanh for the candidate g
- (C) tanh applied to $c_t$ in $h_t=o_t\odot\tanh(c_t)$
- (D) ReLU for g
- (E) Softmax over gates

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct.
- (D) The candidate uses tanh.
- (E) No softmax.

</details>

**Q37 (single).** You want an effective forget-gate bias of 1. Which assignment achieves it?

- (A) `bias_ih_l0[0:H] = 1`
- (B) `bias_ih_l0[H:2H] = 1` and leave `bias_hh_l0[H:2H] = 0`
- (C) `bias_ih_l0[H:2H] = 1` and `bias_hh_l0[H:2H] = 1`
- (D) `bias_hh_l0[3H:4H] = 1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The forget gate is the second block; only the sum of the two biases matters.

- (A) That is the input gate.
- (B) Correct (setting both to 0.5, as in Section 14.4, also works).
- (C) Gives an effective bias of 2.
- (D) That is the output gate.

</details>

**Q38 (single).** In Section 14.4, the gates were forced to $f\approx0.99995$ and $i\approx4.5\times10^{-5}$. After 100 steps a cell starting at 0.7 held

- (A) 0.0
- (B) about 0.6968
- (C) 0.7 exactly
- (D) about 0.26

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $0.7\cdot0.99995^{100}\approx0.6965$ plus small input contributions; the run printed 0.6968.

- (A) A vanilla RNN would forget; the LSTM does not.
- (B) Correct.
- (C) $f<1$ slightly decays it.
- (D) No.

</details>

**Q39 (multiple — select all that apply).** When porting LSTM weights from another framework to PyTorch, you must check

- (A) the gate order of the stacked weight blocks
- (B) whether the source has one or two bias vectors
- (C) whether weights are stored as $W$ or $W^\top$
- (D) the activation functions (e.g. hard sigmoid in some old Keras models)
- (E) nothing — LSTMs are standardised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct; each is a known source of silent mismatches.
- (E) Implementations differ in all of the above.

</details>

**Q40 (multiple — select all that apply).** What is `lstm.weight_ih_l0.chunk(4, 0)[2]`?

- (A) The input-gate weights
- (B) The forget-gate weights
- (C) The cell-candidate (g) weights
- (D) the block whose pre-activation goes through tanh to form the candidate $g_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.** Index 2 in the order i, f, g, o.

- (A) Index 0.
- (B) Index 1.
- (C) Correct.
- (D) Correct: the same block described by its role.

</details>

**Q41 (single).** With `proj_size=P`, `weight_hh_l0` of an LSTM has shape

- (A) $(4H, H)$
- (B) $(4H, P)$
- (C) $(4P, P)$
- (D) $(P, H)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The recurrent input is the projected $h$ of size $P$.

- (A) Without projection.
- (B) Correct.
- (C) Gates still have $H$ units each.
- (D) That is `weight_hr_l0`.

</details>

**Q42 (multiple — select all that apply).** Which statements about the output gate are true?

- (A) It controls how much of the cell is exposed in $h_t$
- (B) It affects $c_t$
- (C) With $o_t=0$ the hidden state is zero but the cell can still carry memory
- (D) It uses a sigmoid
- (E) It is computed from $x_t$ and $h_{t-1}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A) Correct.
- (B) $c_t$ is computed without $o_t$.
- (C) Correct.
- (D) Correct.
- (E) Correct.

</details>

**Q43 (single).** Which loop body reproduces one LSTM step in PyTorch's convention?

```python
# no-check
gates = x @ W_ih.T + b_ih + h @ W_hh.T + b_hh
i, f, g, o = gates.chunk(4, 1)
```

then

- (A) `c = f.sigmoid()*c + i.sigmoid()*g.tanh(); h = o.sigmoid()*c.tanh()`
- (B) `c = f*c + i*g; h = o*c`
- (C) `c = i.sigmoid()*c + f.sigmoid()*g.tanh(); h = o.sigmoid()*c`
- (D) `h = o.sigmoid()*c.tanh(); c = f.sigmoid()*c + i.sigmoid()*g.tanh()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct (matched `nn.LSTM` to $3\times10^{-8}$ in Section 14.4).
- (B) Missing the nonlinearities.
- (C) Gates swapped and missing tanh on $c$.
- (D) Uses the old cell to compute $h$ before updating it.

</details>

**Q44 (multiple — select all that apply).** LSTM vs GRU parameter ratio for the same $I, H$?

- (A) 1:1
- (B) 4:3
- (C) the same ratio as 144 : 108 (for $I=3$, $H=4$)
- (D) 2:1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.** 4 gate blocks vs 3 (144 vs 108 for $I=3,H=4$).

- (A) No.
- (B) Correct.
- (C) Correct: $144/108=4/3$.
- (D) No.

</details>

---

## Part E — GRU (Q45–Q52)

**Q45 (single).** In PyTorch's GRU, the hidden update is

- (A) $h_t=z_t\odot n_t+(1-z_t)\odot h_{t-1}$
- (B) $h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}$
- (C) $h_t=r_t\odot h_{t-1}+n_t$
- (D) $h_t=n_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $z\approx1$ keeps the old state.

- (A) The convention of some papers; not PyTorch's.
- (B) Correct.
- (C) The reset gate acts inside $n_t$.
- (D) Ignores the update gate.

</details>

**Q46 (single).** In PyTorch's GRU candidate $n_t$, the reset gate multiplies

- (A) $h_{t-1}$ before the matrix product
- (B) $(W_{hn}h_{t-1}+b_{hn})$
- (C) $x_t$
- (D) $(W_{in}x_t+b_{in})$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The cuDNN "reset-after" convention.

- (A) The original paper's variant; it differed from PyTorch by up to 0.27 in Section 14.5.
- (B) Correct.
- (C), (D) The reset gate acts on the recurrent contribution.

</details>

**Q47 (single).** The gate order in a GRU's stacked weights is

- (A) z, r, n
- (B) r, z, n
- (C) n, r, z
- (D) i, f, o

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C) Wrong order.
- (B) Correct.
- (D) Those are LSTM gate names.

</details>

**Q48 (multiple — select all that apply).** Which statements about GRU vs LSTM are supported by the literature cited in the chapter?

- (A) The GRU has 3/4 of the LSTM's parameters
- (B) The GRU always outperforms the LSTM
- (C) Neither dominates across tasks
- (D) The GRU has no separate cell state
- (E) The GRU cannot learn long-range dependencies

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct.
- (B) Empirical studies found no consistent winner.
- (C) Correct (Chung et al., 2014; Jozefowicz et al., 2015).
- (D) Correct.
- (E) Its update gate gives a gated additive path, like the LSTM's forget gate.

</details>

**Q49 (single).** `nn.GRU(3, 4)` has how many parameters?

- (A) 84
- (B) 108
- (C) 144
- (D) 96

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $3\cdot4\cdot(3+4+2)=108$.

- (A) Forgets one set of biases and miscounts.
- (B) Correct.
- (C) The LSTM count.
- (D) $3\cdot4\cdot8$: one bias vector only.

</details>

**Q50 (multiple — select all that apply).** A from-scratch `MyGRUCell` loads `nn.GRUCell`'s `state_dict` and matches it exactly. What must be true?

- (A) The parameter names are `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`
- (B) The gate blocks are split in the order r, z, n
- (C) The reset gate multiplies $W_{hn}h+b_{hn}$
- (D) The update uses $(1-z)n+zh$
- (E) The cell uses an LSTM-style cell state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct, as in Exercise 14.5.
- (E) GRUs have no separate cell state.

</details>

**Q51 (single).** With $z_t=1$ for all $t$, a GRU's hidden state

- (A) is reset to zero
- (B) never changes from $h_0$
- (C) equals the input
- (D) equals $n_t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $h_t=0\cdot n_t+1\cdot h_{t-1}$.

- (A) That would be $z=0$ with $n=0$.
- (B) Correct: perfect memory.
- (C), (D) Not with $z=1$.

</details>

**Q52 (single).** Why reproduce a layer's equations numerically before trusting a reimplementation?

- (A) It is required by PyTorch
- (B) Small convention differences (gate order, reset placement, bias handling) produce different models that still run and train
- (C) It speeds up training
- (D) It reduces memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not required, just wise.
- (B) Correct: the paper-style GRU differed by 0.27 while looking plausible.
- (C), (D) Irrelevant.

</details>

---

## Part F — Variable lengths: padding, masking, packing (Q53–Q64)

**Q53 (single).** A batch with lengths `[5, 2, 4]` is packed. What is `packed.batch_sizes`?

- (A) `[3, 3, 2, 2, 1]`
- (B) `[5, 4, 2]`
- (C) `[1, 2, 2, 3, 3]`
- (D) `[3, 2, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The number of sequences still active at each time step: all 3 at $t=0,1$; lengths 5 and 4 at $t=2,3$; only length 5 at $t=4$.

- (A) Correct (printed in Section 14.6).
- (B) Those are the sorted lengths.
- (C) Reversed.
- (D) Not per time step.

</details>

**Q54 (single).** `packed.data` for lengths `[5, 2, 4]` and input size 3 has shape

- (A) `(15, 3)`
- (B) `(11, 3)`
- (C) `(3, 5, 3)`
- (D) `(5, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $5+2+4=11$ valid steps, no padding.

- (A) Counts the padding.
- (B) Correct.
- (C) The padded tensor.
- (D) One sequence.

</details>

**Q55 (multiple — select all that apply).** Running a unidirectional GRU on a right-padded batch *without* packing:

- (A) `h_n` of shorter sequences is wrong
- (B) outputs at valid positions are correct
- (C) outputs at padded positions are meaningful
- (D) the longest sequence's `h_n` is correct
- (E) the error disappears if the pad value is 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: it continues through pad steps (errors 0.474 and 0.154 in Section 14.6).
- (B) Correct for a unidirectional RNN: valid positions come before any padding.
- (C) They are states after processing padding.
- (D) Correct: error 0.0.
- (E) Zero inputs still change the state through $W_{hh}$ and the biases.

</details>

**Q56 (single).** What must `lengths` be for `pack_padded_sequence`?

- (A) A CUDA tensor on the same device as the input
- (B) A 1D CPU int64 tensor or a list of ints
- (C) A float tensor
- (D) A boolean mask

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Passing CUDA lengths raises an error.
- (B) Correct.
- (C), (D) Not accepted.

</details>

**Q57 (single).** With `enforce_sorted=True` (default) and lengths `[2, 5, 4]`:

- (A) PyTorch sorts them for you
- (B) a `RuntimeError` is raised because lengths are not sorted in decreasing order
- (C) the result is silently wrong
- (D) only the first sequence is used

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Pass `enforce_sorted=False` to let PyTorch sort and unsort.

- (A) Only with `enforce_sorted=False`.
- (B) Correct.
- (C) It fails loudly.
- (D) No.

</details>

**Q58 (multiple — select all that apply).** When an RNN is applied to a `PackedSequence` built with `enforce_sorted=False`:

- (A) the returned `h_n` is in the original batch order
- (B) `h_n` holds each sequence's state at its own last valid step
- (C) the output is also a `PackedSequence`
- (D) you must unsort `h_n` yourself
- (E) the padded output positions after `pad_packed_sequence` are zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: PyTorch applies `unsorted_indices`.
- (B) Correct.
- (C) Correct.
- (D) Done automatically.
- (E) Correct (`padding_value=0.0` by default).

</details>

**Q59 (multiple — select all that apply).** Which builds a boolean mask of valid positions with shape $(N, L)$?

- (A) `torch.arange(L)[None, :] < lengths[:, None]`
- (B) `torch.arange(L) < lengths`
- (C) `lengths[None, :] < torch.arange(L)[:, None]`
- (D) `torch.arange(L).expand(N, L) < lengths.unsqueeze(1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.**

- (A) Correct: broadcasting a row of positions against a column of lengths.
- (B) Shapes $(L,)$ and $(N,)$ do not broadcast (unless $N=L$, which would be a silent bug).
- (C) Gives the transpose with the inequality reversed: an $(L,N)$ mask of padding.
- (D) Correct: the same comparison with explicit expansion; broadcasting makes the `expand` unnecessary.

</details>

**Q60 (single).** Masked MSE over valid positions should divide the summed squared error by

- (A) $N\cdot L_\text{max}$
- (B) `mask.sum()`
- (C) $N$
- (D) $L_\text{max}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** In Exercise 14.4 the naive mean was biased low by the valid fraction 0.67.

- (A) Includes padding in the denominator.
- (B) Correct.
- (C), (D) Not per element.

</details>

**Q61 (multiple — select all that apply).** Which correctly obtain the last valid output from padded unidirectional output `out` $(N,L,H)$?

- (A) `out[torch.arange(N), lengths - 1]`
- (B) `out.gather(1, (lengths - 1).view(N, 1, 1).expand(N, 1, H)).squeeze(1)`
- (C) `out[:, -1]`
- (D) `h_n[-1]` from a packed run
- (E) `out.max(1).values`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Correct (Exercise 14.3).
- (C) Gives a padded position for shorter sequences.
- (D) Correct, if the RNN was run on a packed sequence.
- (E) A max-pool over time, a different operation.

</details>

**Q62 (multiple — select all that apply).** For token classification with padded targets, the simplest way to exclude padding from `F.cross_entropy` is

- (A) set padded targets to 0
- (B) set padded targets to `-100` (the default `ignore_index`)
- (C) multiply logits by the mask
- (D) compute per-token losses with `reduction="none"` and average them over valid positions with a boolean mask

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** Ignored targets contribute nothing and are excluded from the mean.

- (A) Class 0 is a real class; the model would be trained to predict it at pads.
- (B) Correct.
- (C) Zero logits still produce a loss for the pad targets.
- (D) Correct: the explicit masking idiom of Section 14.6; more code, same result.

</details>

**Q63 (multiple — select all that apply).** `pad_packed_sequence(out, batch_first=True, total_length=T)`:

- (A) returns `(padded_output, lengths)`
- (B) pads to `T` rather than to the longest sequence in the batch
- (C) is needed when targets have a fixed length larger than the batch's maximum
- (D) changes the RNN's output values
- (E) restores the original batch order

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct (also under `DataParallel`).
- (D) It only reshapes and pads.
- (E) Correct.

</details>

**Q64 (single).** Bucketing sequences by length in the data loader primarily

- (A) improves accuracy
- (B) reduces computation wasted on padding
- (C) is required for packing
- (D) removes the need for masks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not directly.
- (B) Correct.
- (C) Packing works with any lengths.
- (D) Batches still contain different lengths.

</details>

---

## Part G — Bidirectional and stacked RNNs (Q65–Q72)

**Q65 (single).** For a single-layer bidirectional GRU (`batch_first=True`, hidden $H$), the backward direction's final state equals

- (A) `output[:, -1, H:]`
- (B) `output[:, 0, H:]`
- (C) `output[:, -1, :H]`
- (D) `output[:, 0, :H]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The backward RNN reads from the end to the start; its final state is at position 0.

- (A) The backward state after reading only the last token (the classic bug; printed `False`).
- (B) Correct.
- (C) The forward final state.
- (D) The forward state after one token.

</details>

**Q66 (single).** `h_n` of a 2-layer bidirectional GRU has shape $(4,N,H)$. Which line extracts the top layer's forward and backward states?

- (A) `h = h_n.view(2, 2, N, H); h[-1, 0], h[-1, 1]`
- (B) `h_n[0], h_n[1]`
- (C) `h_n[:, -1]`
- (D) `h_n.view(N, 2, 2, H)[:, -1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The documented ordering is (layer, direction).

- (A) Correct.
- (B) Layer 0's forward and backward states.
- (C) Indexes the batch.
- (D) Scrambles the batch and layer dimensions.

</details>

**Q67 (multiple — select all that apply).** Bidirectional RNNs are appropriate for

- (A) tagging every token of a complete sentence
- (B) encoding a complete sequence for classification
- (C) next-step forecasting
- (D) autoregressive text generation
- (E) the encoder of a seq2seq model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B), (E) Correct: the whole input is available.
- (C), (D) The future is unknown at prediction time; a bidirectional model would peek.

</details>

**Q68 (single).** The backward half of a bidirectional RNN's output equals

- (A) a unidirectional RNN (with the `_reverse` weights) run on the flipped sequence, with its output flipped back
- (B) the forward half flipped
- (C) the forward half negated
- (D) the gradient of the forward half

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Verified in Section 14.7.

- (A) Correct.
- (B), (C), (D) The backward direction has its own weights.

</details>

**Q69 (single).** In Worked example 14.11.2, why can a unidirectional tagger not solve the task perfectly?

- (A) It has too few parameters
- (B) The label at position $t$ depends on whether a closing marker appears *after* $t$
- (C) Packing is incompatible with unidirectional RNNs
- (D) The loss ignores padding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Capacity is not the limit; information is.
- (B) Correct.
- (C) Packing works with both.
- (D) Ignoring padding is correct behaviour.

</details>

**Q70 (multiple — select all that apply).** In a stacked RNN with `num_layers=3`:

- (A) layer 1 takes layer 0's output sequence as input
- (B) `output` contains only the top layer's states
- (C) `h_n` contains the final state of every layer
- (D) `dropout` applies after layers 0 and 1 only
- (E) all layers share weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Each layer has its own `weight_*_l{k}`.

</details>

**Q71 (single).** Without packing, the backward direction of a bidirectional RNN on a right-padded batch

- (A) is correct
- (B) starts on pad tokens, so its states at valid positions are corrupted for shorter sequences
- (C) skips padding automatically
- (D) raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 14.8 showed non-zero errors for all but the longest sequence.

- (A) Only for the longest sequence.
- (B) Correct.
- (C) Only packing skips padding.
- (D) No error is raised.

</details>

**Q72 (single).** A sentence embedding from a 1-layer bidirectional encoder is commonly built as

- (A) `torch.cat([h_n[0], h_n[1]], dim=1)`
- (B) `output[:, -1]`
- (C) `h_n.sum()`
- (D) `output[:, 0, :H]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Forward final state (after the whole sequence) and backward final state (after reading it backwards).

- (A) Correct (with packing for padded batches).
- (B) Includes the backward state after one token.
- (C) A scalar.
- (D) The forward state after one token.

</details>

---

## Part H — Encoder–decoder models and teacher forcing (Q73–Q81)

**Q73 (multiple — select all that apply).** Teacher forcing means that during training the decoder receives as input at step $t$

- (A) its own prediction from step $t-1$
- (B) the ground-truth token $y_{t-1}$
- (C) the ground-truth token $y_t$
- (D) the target sequence shifted right by one position (start token first), read at position $t$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** Targets shifted right, starting with a start token.

- (A) That is free-running (inference) mode.
- (B) Correct.
- (C) Feeding $y_t$ lets the model copy the answer — an off-by-one bug.
- (D) Correct: the same input described as the shifted target sequence.

</details>

**Q74 (multiple — select all that apply).** Exposure bias refers to

- (A) the mismatch between training on correct prefixes and testing on the model's own (possibly wrong) prefixes
- (B) a mitigation called scheduled sampling
- (C) an overfitting problem caused by large batch size
- (D) errors compounding during free-running generation
- (E) the bias vector of the decoder

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: scheduled sampling is a remedy.
- (C) Unrelated.
- (D) Correct, the consequence.
- (E) Unrelated.

</details>

**Q75 (single).** Why is sequence reversal a hard test for a GRU encoder–decoder without attention?

- (A) Reversal needs a nonlinear output
- (B) The first output digit is the last input digit, and the whole sequence must survive the fixed-size context vector
- (C) GRUs cannot output digits
- (D) The vocabulary is too large

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Nonlinearity is not the issue.
- (B) Correct: the bottleneck must store all digits in order.
- (C) No.
- (D) Ten digits is tiny.

</details>

**Q76 (single).** How should a seq2seq model be evaluated?

- (A) With teacher forcing, as in training
- (B) With free-running decoding (greedy, sampling or beam search)
- (C) By the training loss only
- (D) On the training set

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Overestimates real performance.
- (B) Correct.
- (C), (D) Do not measure generalisation of generation.

</details>

**Q77 (multiple — select all that apply).** Which statements about beam search are true?

- (A) Beam width 1 is greedy decoding
- (B) It keeps the $k$ highest-scoring partial sequences at each step
- (C) It is guaranteed to find the most probable sequence for any model and any $k$
- (D) For a bigram model, $k=V$ makes it exact
- (E) Length normalisation is often used because log-probabilities favour short outputs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B) Correct.
- (C) Only exhaustive search is guaranteed; beam search is a heuristic.
- (D) Correct: the best prefix ending in each token is retained (Exercise 14.10).
- (E) Correct.

</details>

**Q78 (single).** The decoder's output layer in the seq2seq example produces logits over

- (A) the hidden units
- (B) the output vocabulary (10 digits)
- (C) the input positions
- (D) the start token only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `nn.Linear(hid, V)`.

- (A) Hidden units are the input to the head.
- (B) Correct. (The start token is input-only, hence `nn.Embedding(V + 1, emb)` for decoder inputs.)
- (C) Pointing to input positions would be a pointer network.
- (D) No.

</details>

**Q79 (single).** In the scheduled-sampling code, why is `.detach()` applied to `argmax` predictions fed back?

- (A) `argmax` is differentiable and would otherwise leak gradients
- (B) `argmax` is non-differentiable anyway; detaching documents that no gradient flows through the sampled token
- (C) It saves GPU memory by deleting the encoder
- (D) It is required to avoid an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Integer indices carry no gradient; the detach is for clarity.

- (A) `argmax` has no gradient.
- (B) Correct.
- (C) No.
- (D) It would work without it.

</details>

**Q80 (multiple — select all that apply).** Which are valid remedies for the fixed-size context-vector bottleneck?

- (A) Attention over all encoder states (Bahdanau et al., 2015)
- (B) Bidirectional encoders
- (C) Reversing the source sequence (Sutskever et al., 2014)
- (D) Larger hidden size
- (E) Removing the encoder

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: the real fix (Chapter 15).
- (B) Correct: richer encodings.
- (C) Correct: shortens dependencies between early source and early target tokens.
- (D) Correct, partially.
- (E) Then nothing conditions on the input.

</details>

**Q81 (single).** A seq2seq model reaches near-zero training loss in a few steps but outputs garbage at inference. The most likely bug is

- (A) learning rate too low
- (B) the decoder input at step $t$ is the target $y_t$ (no right shift), so it learns to copy
- (C) too few layers
- (D) gradient clipping

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Would slow training, not make it trivially fast.
- (B) Correct: an off-by-one leak.
- (C), (D) Would not produce this pattern.

</details>

---

## Part I — Time-series forecasting (Q82–Q90)

**Q82 (single).** The correct way to split a time series into training and test data is

- (A) random shuffling of windows
- (B) chronologically: train on the past, test on the future
- (C) alternating windows
- (D) using the same data for both

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Overlapping windows leak the future into training.
- (B) Correct.
- (C) Still leaks through overlap and autocorrelation.
- (D) No evaluation of generalisation.

</details>

**Q83 (multiple — select all that apply).** Which baselines should a forecaster be compared against?

- (A) Persistence $\hat x_{t+1}=x_t$
- (B) Linear autoregression AR($p$)
- (C) Seasonal persistence for periodic data
- (D) A random forecaster
- (E) The test set itself

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct; cheap and often strong.
- (D) Too weak to be informative.
- (E) That would be cheating.

</details>

**Q84 (single).** What does `x.unfold(0, w + 1, 1)` produce for a 1D tensor of length $T$?

- (A) $(T, w+1)$
- (B) $(T-w, w+1)$ windows, as a view
- (C) $(w+1, T)$
- (D) a copy of $x$ reshaped

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** All windows of size $w+1$ with step 1: $T-(w+1)+1=T-w$ of them, sharing storage with $x$.

- (A) Too many windows.
- (B) Correct.
- (C) Wrong orientation.
- (D) It is a strided view, not a copy.

</details>

**Q85 (single).** Statistics for normalisation must come from

- (A) the whole series
- (B) the training segment only
- (C) the test segment
- (D) each test window, using future values

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Leaks information about the test period.
- (B) Correct.
- (C) Leaks.
- (D) Uses the future. (Per-window normalisation of the *input* window only, like RevIN, is fine.)

</details>

**Q86 (multiple — select all that apply).** In recursive multi-step forecasting:

- (A) one-step predictions are fed back as inputs
- (B) errors compound over the horizon
- (C) one model is trained for one-step prediction
- (D) all horizons are predicted by separate heads in one shot
- (E) small one-step error guarantees small long-horizon error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct.
- (D) That is the direct strategy.
- (E) Rollouts can diverge despite tiny one-step error.

</details>

**Q87 (single).** For a chaotic system with largest Lyapunov exponent $\lambda_1$, a natural unit for forecast horizons is

- (A) the sampling interval
- (B) the Lyapunov time $1/\lambda_1$
- (C) the training time
- (D) the number of parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Errors grow like $e^{\lambda_1t}$; valid times are reported in units of $1/\lambda_1$.

- (A) Depends on the arbitrary sampling.
- (B) Correct.
- (C), (D) Unrelated.

</details>

**Q88 (single).** In the Lorenz example, the network predicts `x[:, -1] + head(...)`. Why?

- (A) To make the model causal
- (B) It learns the increment (a residual), which is small and well-conditioned for a finely sampled smooth trajectory
- (C) To make the model linear
- (D) It is required by `nn.LSTM`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Learning $x_{t+1}-x_t$ (like an integrator step) is easier than learning $x_{t+1}$ from scratch.

- (A) Causality comes from using only past windows.
- (B) Correct.
- (C) The head is nonlinear through the LSTM.
- (D) No.

</details>

**Q89 (multiple — select all that apply).** Which practices inflate forecasting results?

- (A) Normalising with statistics of the whole series
- (B) Shuffling before splitting
- (C) Reporting only one-step error for a long-horizon application
- (D) Comparing against persistence
- (E) Using a bidirectional encoder over the forecast window

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (E) Leak future information.
- (C) Hides rollout divergence.
- (D) An honest baseline.

</details>

**Q90 (single).** Why is persistence hard to beat at short horizons with fine time steps?

- (A) Because neural networks cannot learn identity maps
- (B) Because consecutive samples are highly correlated, so $x_t$ is already an excellent predictor of $x_{t+1}$
- (C) Because persistence uses the future
- (D) Because of float round-off

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) They can, especially with residual outputs.
- (B) Correct; report skill relative to persistence.
- (C) It uses only the present value.
- (D) No.

</details>

---

## Part J — Truncated BPTT, performance and modern recurrences (Q91–Q100)

**Q91 (single).** In truncated BPTT, the hidden state is carried between chunks and

- (A) reset to zero
- (B) detached with `h = h.detach()`
- (C) cloned with gradient
- (D) multiplied by the forget gate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The forward pass keeps the memory; the gradient is cut at the chunk boundary.

- (A) Resetting loses the memory (Exercise 14.7 showed outputs change).
- (B) Correct.
- (C) Keeps the graph growing.
- (D) Not a TBPTT operation.

</details>

**Q92 (single).** Without `detach`, the second chunk's `backward()` raises

- (A) `RuntimeError: Trying to backward through the graph a second time ...`
- (B) `CUDA out of memory`
- (C) a shape error
- (D) nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The first chunk's saved tensors were freed after its backward.

- (A) Correct (Section 14.10).
- (B) Possible only with `retain_graph=True` and long streams.
- (C) Shapes are fine.
- (D) It fails.

</details>

**Q93 (multiple — select all that apply).** Why is `retain_graph=True` the wrong fix for Q92?

- (A) Each step back-propagates through the entire history: quadratic cost
- (B) Memory grows without bound
- (C) It changes the forward pass
- (D) It defeats the purpose of truncation
- (E) It is not a valid PyTorch argument

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) The forward pass is unchanged.
- (E) It is valid ([Chapter 4](../chapters/04-autograd-basics.md)), just wrong here.

</details>

**Q94 (single).** For batched TBPTT on one long series, the batch should be formed by

- (A) random windows each chunk
- (B) splitting the series into $N$ contiguous sub-streams placed side by side, so that row $n$ of chunk $j+1$ continues row $n$ of chunk $j$
- (C) repeating the same chunk $N$ times
- (D) shuffling time steps

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Only then is the carried state meaningful.

- (A) Breaks the continuity the state relies on.
- (B) Correct.
- (C) No diversity.
- (D) Destroys the sequence.

</details>

**Q95 (single).** Why is `nn.LSTM` faster than a Python loop over `nn.LSTMCell`?

- (A) It uses a different, simpler model
- (B) One fused kernel per layer (cuDNN on GPU) instead of one Python call and several kernel launches per time step
- (C) It skips the backward pass
- (D) It uses fewer parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 14.10 checked that both give the same result.

- (A) Same equations.
- (B) Correct.
- (C) Both support autograd.
- (D) Same parameters.

</details>

**Q96 (multiple — select all that apply).** When should you use `LSTMCell`/`GRUCell` loops instead of the fused layers?

- (A) When each step needs custom logic (attention, scheduled sampling)
- (B) For autoregressive decoding one step at a time
- (C) Always, because they are faster
- (D) When an external memory is read at each step
- (E) To get packed-sequence support

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) Correct.
- (C) They are slower.
- (E) Packing is a feature of the fused layers.

</details>

**Q97 (single).** A linear recurrence $h_t=a_t\odot h_{t-1}+b_t$ can be trained in parallel because

- (A) it has no parameters
- (B) its solution is a cumulative product/sum computable with a parallel (associative) scan
- (C) it is equivalent to attention
- (D) it has no hidden state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 14.11 used `cumsum` and `logcumsumexp`.

- (A) $a_t, b_t$ come from learned projections in practice.
- (B) Correct.
- (C) Related (linear attention is a linear recurrence) but not the reason.
- (D) It has one.

</details>

**Q98 (multiple — select all that apply).** Which are modern models built on (linear) recurrences?

- (A) S4
- (B) Mamba
- (C) RWKV
- (D) ResNet
- (E) xLSTM

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C), (E) Correct.
- (D) A convolutional network.

</details>

**Q99 (single).** In an echo state network, what is trained?

- (A) All recurrent weights by BPTT
- (B) Only the linear readout, e.g. by ridge regression
- (C) Only the input weights
- (D) Nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The reservoir is fixed and random (Exercise 14.12).

- (A) That is ordinary RNN training.
- (B) Correct.
- (C) Input weights are random and fixed.
- (D) The readout is trained.

</details>

**Q100 (multiple — select all that apply).** RNNs remain a good choice for

- (A) streaming inference with constant memory per step
- (B) on-device models with small compute budgets
- (C) small-data dynamical-systems modelling and control
- (D) training trillion-token language models as fast as possible on GPUs
- (E) physical reservoir computing with a trained readout

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) Correct.
- (D) Sequential training is the RNN's weakness; transformers and parallelisable linear recurrences dominate there.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can implement, debug and train recurrent models, and reason about their dynamics. |
| 75–89 | Solid: revisit the parts where you lost points and redo the related exercises. |
| 60–74 | Working knowledge: re-read Sections 14.2, 14.6 and 14.7 (API, packing, bidirectional layouts) and run the code. |
| below 60 | Start again from Section 14.1 with a Python session open next to the text. |
