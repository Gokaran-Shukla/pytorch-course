# Chapter 13 quiz — Convolutional networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 13](../chapters/13-cnns.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options and you should select all of them. Work each question on paper (or in a Python session) before opening the answer. Every explanation goes through all the options, so read them even when you got the question right. Code snippets are for reasoning; every output claimed in an answer was produced with PyTorch 2.x on CPU.

---

## Part A — Why convolutions (Q1–Q8)

**Q1 (single).** Which property does a convolution layer with circular padding and stride 1 have exactly?

- (A) Invariance to translations of the input
- (B) Equivariance to translations of the input
- (C) Equivariance to rotations of the input
- (D) Invariance to rescaling of the input

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Shifting the input shifts the output by the same amount: $f(T_sx)=T_sf(x)$.

- (A) Invariance would mean the output does not change at all; a feature map moves with the input. Invariance needs global pooling on top.
- (B) Correct: weight sharing plus periodic boundaries make the layer commute with shifts.
- (C) A generic learned kernel is not rotation-symmetric, so rotations are not respected (group convolutions are needed, Exercise 13.13).
- (D) Rescaling the image changes object sizes relative to the fixed kernel size; nothing guarantees invariance.

</details>

**Q2 (multiple — select all that apply).** Which prior assumptions about images are built into a convolution layer?

- (A) Locality: outputs depend on a small neighbourhood
- (B) Stationarity: the same pattern detector is useful at every position
- (C) Pixel values are bounded in $[0,1]$
- (D) Translation equivariance of the feature extraction
- (E) Objects are always centred

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the kernel has a small support $k\times k$.
- (B) Correct: weight sharing across positions encodes stationarity.
- (C) Convolution makes no assumption on the value range; normalisation is a separate preprocessing choice.
- (D) Correct: a direct consequence of weight sharing (exact with periodic padding, approximate otherwise).
- (E) The opposite: convolution treats all positions alike, so it does not need centred objects.

</details>

**Q3 (multiple — select all that apply).** How many parameters does `nn.Conv2d(3, 16, kernel_size=3)` have?

- (A) 432
- (B) 448
- (C) $16\cdot(3\cdot3\cdot3+1)$
- (D) 50,348,032

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.** Weights $16\cdot3\cdot3\cdot3=432$ plus 16 biases $=448$.

- (A) 432 forgets the bias (`bias=True` is the default).
- (B) Correct.
- (C) Correct: the same count written as (weights per output channel + 1 bias) × 16 output channels.
- (D) That is the dense layer between $3\times32\times32$ and $16\times32\times32$ tensors from Section 13.1; the conv's count is independent of image size.

</details>

**Q4 (multiple — select all that apply).** Deep-learning "convolution" as computed by `F.conv2d` is mathematically

- (A) a true convolution (kernel flipped)
- (B) a cross-correlation (kernel not flipped)
- (C) the same operation as `scipy.signal.correlate2d` (applied per channel pair and summed over input channels)
- (D) a convolution in 1D and a correlation in 2D

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.** $y_{ij}=\sum_{uv}w_{uv}x_{i+u,j+v}$ — no flip.

- (A) A true convolution flips the kernel; `scipy.signal.convolve2d` does, PyTorch does not.
- (B) Correct.
- (C) Correct: Exercise 13.4 shows agreement with `correlate2d` to round-off.
- (D) All `ConvNd` layers use cross-correlation consistently.

</details>

**Q5 (single).** In Section 13.1, a conv layer with zero padding was tested for shift equivariance. Where did the error appear?

- (A) Uniformly across the image
- (B) Only near the image borders
- (C) Only at the image centre
- (D) Nowhere; zero padding is exactly equivariant to circular shifts

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The circular shift wraps pixels around, but zero padding does not wrap, so the outputs differ only where the kernel touches a border; the interior error was exactly 0.

- (A) Interior pixels see identical neighbourhoods before and after shifting.
- (B) Correct.
- (C) The centre is the region furthest from any border, hence exact.
- (D) The maximal error was about 1.4, far from zero.

</details>

**Q6 (multiple — select all that apply).** Which operations break exact translation equivariance of a CNN (with circular padding) for a 1-pixel shift?

- (A) A stride-2 convolution
- (B) A $2\times2$ max-pool with stride 2
- (C) A stride-1 $3\times3$ convolution
- (D) A pointwise ReLU
- (E) A stride-1 $1\times1$ convolution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Correct: subsampling picks different pixels after an odd shift (aliasing).
- (B) Correct: same reason; pooling windows move relative to the grid.
- (C) Stride-1 conv with circular padding is exactly equivariant.
- (D) Pointwise functions commute with any permutation of positions, including shifts.
- (E) A $1\times1$ conv is pointwise in space, hence equivariant.

</details>

**Q7 (single).** A classifier needs a translation-*invariant* output. Which final layer achieves it on top of an equivariant feature extractor?

- (A) `nn.Flatten()` followed by `nn.Linear`
- (B) `nn.AdaptiveAvgPool2d(1)` followed by `nn.Linear`
- (C) Another stride-1 conv layer
- (D) `nn.Dropout2d`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Averaging over all positions removes positional information; a shifted map has the same mean (exactly so with circular padding).

- (A) Flatten keeps each position as a separate input to the linear layer, which can learn position-dependent weights.
- (B) Correct.
- (C) A conv layer is equivariant, not invariant.
- (D) Dropout is a regulariser and does not change the symmetry.

</details>

**Q8 (multiple — select all that apply).** For which scientific data is `padding_mode="circular"` physically appropriate?

- (A) Spin configurations of a lattice model with periodic boundary conditions
- (B) A charge density sampled in a crystal's unit cell
- (C) A photograph of a cat
- (D) A 2D turbulence snapshot from a pseudo-spectral (periodic) simulation
- (E) A chest X-ray

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the lattice is a torus; neighbours wrap around.
- (B) Correct: the density is periodic with the lattice.
- (C) The left and right edges of a photograph are unrelated; wrapping invents fake neighbours.
- (D) Correct: spectral solvers impose periodicity.
- (E) A medical image is not periodic; zero or reflect padding is more sensible.

</details>

---

## Part B — Convolution mechanics: shapes, padding, stride, dilation (Q9–Q24)

**Q9 (single).** What is the output shape?

```python
# no-check
conv = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
conv(torch.randn(8, 3, 224, 224)).shape
```

- (A) `(8, 64, 224, 224)`
- (B) `(8, 64, 112, 112)`
- (C) `(8, 64, 109, 109)`
- (D) `(8, 64, 111, 111)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lfloor(224+6-6-1)/2\rfloor+1=\lfloor223/2\rfloor+1=111+1=112$.

- (A) Would need stride 1.
- (B) Correct (this is the ResNet stem).
- (C) $109$ is what you get with no padding: $\lfloor(224-7)/2\rfloor+1=109$.
- (D) An off-by-one: forgetting the $+1$.

</details>

**Q10 (single).** The weight of `nn.Conv2d(16, 32, 3, groups=4)` has shape

- (A) `(32, 16, 3, 3)`
- (B) `(16, 32, 3, 3)`
- (C) `(32, 4, 3, 3)`
- (D) `(8, 16, 3, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Shape is $(C_\text{out}, C_\text{in}/g, k, k)=(32,16/4,3,3)$.

- (A) That is the `groups=1` shape.
- (B) Swapped in/out — the layout of `ConvTranspose2d`, not `Conv2d`.
- (C) Correct.
- (D) Divides the output channels instead of the input channels.

</details>

**Q11 (single).** Output length of `nn.Conv1d(1, 1, kernel_size=5, dilation=2)` on an input of length 20 (no padding)?

- (A) 16
- (B) 12
- (C) 10
- (D) 11

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Effective extent $d(k-1)+1=9$; $\lfloor(20-8-1)/1\rfloor+1=12$.

- (A) 16 ignores dilation: $20-5+1$.
- (B) Correct.
- (C) 10 would be $20/2$, mistaking dilation for stride.
- (D) Off by one from the correct formula.

</details>

**Q12 (multiple — select all that apply).** Which `nn.Conv2d` configurations keep a $32\times32$ input at $32\times32$?

- (A) `kernel_size=3, padding=1`
- (B) `kernel_size=5, padding=2`
- (C) `kernel_size=3, padding=2, dilation=2`
- (D) `kernel_size=3, padding=1, stride=2`
- (E) `kernel_size=1, padding=0`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.** "Same" size at stride 1 needs $2p=d(k-1)$.

- (A) Correct: $2=1\cdot2$.
- (B) Correct: $4=1\cdot4$.
- (C) Correct: $4=2\cdot2$.
- (D) Stride 2 gives $\lfloor(32+2-3)/2\rfloor+1=16$.
- (E) Correct: a $1\times1$ conv never changes the spatial size at stride 1.

</details>

**Q13 (single).** What happens?

```python
# no-check
nn.Conv2d(3, 8, 3, stride=2, padding="same")
```

- (A) It works and halves the spatial size
- (B) It works and keeps the spatial size
- (C) `ValueError: padding='same' is not supported for strided convolutions`
- (D) It silently falls back to `padding=1`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** "Same" output size is impossible with stride > 1, so the constructor refuses.

- (A) There is no automatic "half" mode.
- (B) Impossible at stride 2.
- (C) Correct: this exact message is raised at construction time.
- (D) PyTorch does not silently change your arguments.

</details>

**Q14 (single).** A NumPy image batch has shape `(8, 32, 32, 3)` (NHWC). You call `nn.Conv2d(3, 16, 3)(torch.from_numpy(x).float())`. What happens?

- (A) It works; PyTorch detects the channel axis automatically
- (B) A `RuntimeError` saying the input was expected to have 3 channels but got 32
- (C) It returns shape `(8, 16, 30, 1)`
- (D) It returns shape `(8, 16, 30, 30)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `Conv2d` reads dimension 1 as channels, which is 32 here, not 3.

- (A) PyTorch never guesses layouts; you must `permute(0, 3, 1, 2)`.
- (B) Correct.
- (C) No output is produced because the channel check fails first.
- (D) That would be the result after permuting to NCHW.

</details>

**Q15 (multiple — select all that apply).** Which statements about `padding_mode` are true?

- (A) `'reflect'` mirrors without repeating the edge sample
- (B) `'replicate'` repeats the edge sample
- (C) `'circular'` wraps around to the opposite edge
- (D) `'zeros'` is the default
- (E) `'reflect'` works with any padding size, even larger than the input

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** For the signal `[1,2,3,4,5]` padded by 2 and viewed through the central tap, Section 13.2 printed reflect `[2,1,2,...,5,4]`, replicate `[1,1,...,5,5]`, circular `[5,1,...,5,1]`.

- (A) Correct: the edge value 1 is not duplicated (…2, | 1, 2…).
- (B) Correct.
- (C) Correct.
- (D) Correct.
- (E) Reflect padding must be smaller than the corresponding input dimension; otherwise PyTorch raises an error.

</details>

**Q16 (single).** For `nn.Conv2d(2, 3, kernel_size=4, padding="same")`, how is the padding distributed along each spatial axis?

- (A) 2 left, 2 right (and the output grows by one)
- (B) 1 left, 2 right
- (C) 2 left, 1 right
- (D) 1.5 on each side, interpolated

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Total padding $d(k-1)=3$, of which $\lfloor3/2\rfloor=1$ goes left/top and 2 right/bottom (Exercise 13.8 verifies this).

- (A) 4 total pixels of padding would make the output one larger, which "same" forbids.
- (B) Correct.
- (C) PyTorch puts the extra pixel at the end, not the start.
- (D) Padding is in whole pixels.

</details>

**Q17 (single).** What does `nn.Conv2d(3, 16, 3, padding=1)` return for an *unbatched* input of shape `(3, 32, 32)`?

- (A) An error: a 4D input is required
- (B) A tensor of shape `(16, 32, 32)`
- (C) A tensor of shape `(1, 16, 32, 32)`
- (D) A tensor of shape `(3, 16, 32, 32)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Conv layers accept unbatched $(C,H,W)$ inputs and return unbatched outputs.

- (A) This was true in very old versions, but PyTorch 2.x supports unbatched inputs.
- (B) Correct.
- (C) The temporary batch dimension is removed again.
- (D) That would treat the 3 channels as a batch of three 1-channel images, which needs `in_channels=1`.

</details>

**Q18 (multiple — select all that apply).** Which are valid reasons to use `bias=False` in a convolution?

- (A) The conv is immediately followed by BatchNorm, which subtracts the per-channel mean
- (B) Bias terms make the layer non-equivariant
- (C) It saves a few parameters and a little memory traffic
- (D) The conv is followed by a GroupNorm/LayerNorm-style normalisation over that channel's statistics (the bias would be removed or redundant)
- (E) Biases cannot be trained with Adam

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: BN removes any constant per-channel offset, so the conv bias has no effect and zero gradient.
- (B) A per-channel constant bias is the same at every position, so it preserves translation equivariance.
- (C) Correct, a minor benefit.
- (D) Correct: GroupNorm with one channel per group (InstanceNorm-like) removes it exactly; with larger groups it is largely redundant with the norm's own affine shift.
- (E) Adam trains biases like any other parameter.

</details>

**Q19 (multiple — select all that apply).** Default initialisation of `nn.Conv2d.weight` in PyTorch is

- (A) all zeros
- (B) `kaiming_uniform_` with `a=sqrt(5)`, i.e. uniform with bound $1/\sqrt{\text{fan\_in}}$
- (C) uniform on $[-1/\sqrt{\text{fan\_in}},\,1/\sqrt{\text{fan\_in}}]$
- (D) orthogonal

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.** `reset_parameters` calls `kaiming_uniform_(weight, a=math.sqrt(5))`, which gives bound $\sqrt{6/((1+5)\,\text{fan\_in})}=1/\sqrt{\text{fan\_in}}$.

- (A) All-zero weights would make all units identical and kill gradient diversity.
- (B) Correct. Note it is *not* the variance-preserving He init for ReLU, which is why ResNets re-initialise with `kaiming_normal_`.
- (C) Correct: that is what `kaiming_uniform_(a=sqrt(5))` works out to ($\sqrt{6/(6\,\text{fan\_in})}$).
- (D) Not the default.

</details>

**Q20 (single).** `x` is float64 and the conv is float32. `nn.Conv2d(3, 8, 3)(x)` gives

- (A) a float64 output (type promotion)
- (B) a float32 output (input silently cast)
- (C) a `RuntimeError` about mismatched input and weight/bias types
- (D) a float16 output

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Unlike element-wise ops, convolution kernels require input and parameters of the same dtype.

- (A) No promotion happens in `conv2d`.
- (B) Nothing is cast silently; you must call `model.double()` or `x.float()`.
- (C) Correct.
- (D) Nothing reduces precision automatically outside `autocast`.

</details>

**Q21 (multiple — select all that apply).** Which statements about dilation are true?

- (A) It enlarges the receptive field without adding parameters
- (B) A $3\times3$ kernel with dilation 2 spans 5 pixels in each direction
- (C) It reduces the spatial resolution like a stride
- (D) Stacks with exponentially increasing dilation grow the receptive field exponentially with depth
- (E) It can create "gridding" artefacts when many layers use the same dilation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: same $k^2$ weights, spread out.
- (B) Correct: extent $d(k-1)+1=5$.
- (C) With matching padding the output size is unchanged; dilation is not subsampling.
- (D) Correct: dilations $1,2,4,8$ give RF 31 in four layers (Section 13.6).
- (E) Correct: repeated equal dilation samples a sparse sub-lattice, leaving gaps; hybrid dilation rates fix this.

</details>

**Q22 (single).** With `stride=2`, `kernel_size=3`, `padding=1`, which input lengths map to an output of 4?

- (A) Only 8
- (B) 7 and 8
- (C) 8 and 9
- (D) 6, 7 and 8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lfloor(n-1)/2\rfloor+1=4$ for $n=7$ ($3+1$) and $n=8$ ($\lfloor3.5\rfloor+1$); $n=9$ gives 5, $n=6$ gives 3.

- (A) Misses that 7 also maps to 4.
- (B) Correct. This many-to-one map is why transposed convs need `output_padding`.
- (C) 9 maps to 5.
- (D) 6 maps to 3.

</details>

**Q23 (multiple — select all that apply).** Which call reproduces `nn.Conv2d(3, 8, 3, padding=1)(x)` given the module `m`?

- (A) `F.conv2d(x, m.weight, m.bias, padding=1)`
- (B) `F.conv2d(x, m.weight.T, m.bias, padding=1)`
- (C) `F.conv2d(m.weight, x, padding=1)`
- (D) `m.forward(x)` (bypassing hooks, but computing the same values)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D.** The functional form takes input, weight, bias and the same hyper-parameters.

- (A) Correct.
- (B) `.T` on a 4D tensor is deprecated and would reverse all dimensions; the weight must stay $(C_\text{out},C_\text{in},k,k)$.
- (C) Arguments in the wrong order.
- (D) Correct for the values: `m(x)` calls `forward` (plus any hooks), so with no hooks registered the result is identical. Prefer `m(x)` in real code.

</details>

**Q24 (multiple — select all that apply).** You must reduce $64\times64$ feature maps to $32\times32$. Which layers do it?

- (A) `nn.Conv2d(c, c, 3, stride=2, padding=1)`
- (B) `nn.MaxPool2d(2)`
- (C) `nn.Conv2d(c, c, 2, stride=2)`
- (D) `nn.AdaptiveAvgPool2d(32)`
- (E) `nn.Conv2d(c, c, 3, padding=1, dilation=2)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct: $\lfloor(64+2-3)/2\rfloor+1=32$.
- (B) Correct: $64/2$.
- (C) Correct: non-overlapping $2\times2$ "patchify" conv.
- (D) Correct: adaptive pooling targets the size directly.
- (E) Dilation 2 with padding 1 gives $64+2-4-1+1=62$, not 32 (and it is not a downsampling layer).

</details>

---

## Part C — im2col, the backward pass and transposed convolution (Q25–Q36)

**Q25 (single).** `F.unfold(torch.randn(1, 3, 8, 8), kernel_size=3)` has shape

- (A) `(1, 27, 36)`
- (B) `(1, 9, 64)`
- (C) `(1, 3, 36, 9)`
- (D) `(1, 27, 64)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Each column holds one patch of $C k^2=27$ values; there are $6\times6=36$ patch positions without padding.

- (A) Correct.
- (B) Forgets the channels and uses the padded number of positions.
- (C) `unfold` returns 3D $(N, Ck^2, L)$, not 4D.
- (D) 64 positions would require padding 1.

</details>

**Q26 (single).** After `cols = F.unfold(x, 3, padding=1)` with `x` of shape $(N,C,H,W)$, which expression computes the convolution with weight `w` of shape $(O,C,3,3)$?

- (A) `(w.view(O, -1) @ cols).view(N, O, H, W)`
- (B) `(cols @ w.view(O, -1)).view(N, O, H, W)`
- (C) `(w @ cols).view(N, O, H, W)`
- (D) `torch.einsum("ncl,ocl->nol", cols, w)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $(O, Ck^2)$ @ $(N, Ck^2, HW)$ broadcasts to $(N, O, HW)$, reshaped to the image.

- (A) Correct.
- (B) Inner dimensions $HW$ and $O$ do not match.
- (C) A 4D weight cannot be matmul'ed with the 3D columns this way.
- (D) `w` is 4D but the subscript `ocl` treats it as 3D, so `einsum` raises a shape error (it would work with `w.view(O, -1)` and subscripts `"ok,nkl->nol"`).

</details>

**Q27 (multiple — select all that apply).** Which statements about im2col + GEMM are true?

- (A) It turns convolution into a single large matrix multiplication
- (B) At stride 1 it copies each input pixel about $k^2$ times
- (C) It is the only algorithm PyTorch backends ever use
- (D) Its memory cost can be large for big feature maps
- (E) It changes the numerical result compared with the definition beyond round-off

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: each pixel appears in up to $k^2$ patches (Section 13.3 measured 2.25 at stride 2, i.e. $9/4$).
- (C) cuDNN and oneDNN choose among direct, implicit GEMM, FFT and Winograd algorithms.
- (D) Correct, which is why implicit-GEMM variants avoid materialising the columns.
- (E) It is the same sum, just reordered; differences are round-off only.

</details>

**Q28 (single).** For $y=\mathrm{conv2d}(x,w)$ with stride 1 and padding $p$, $\partial\mathcal L/\partial x$ is computed by

- (A) `F.conv2d(g, w)`
- (B) `F.conv_transpose2d(g, w, padding=p)`
- (C) `F.conv2d(x, g)`
- (D) `g.sum()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The input gradient is the adjoint (transpose) of the linear map $x\mapsto w*x$, applied to $g$.

- (A) `conv2d(g, w)` would need weight shape $(C_\text{in}, C_\text{out},\dots)$ and is not the adjoint (no flip/transposition).
- (B) Correct, as verified to 0 difference in Section 13.3.
- (C) Correlating the input with the output gradient gives the *weight* gradient (with the right batch/channel arrangement), not the input gradient.
- (D) That is (up to axes) the bias gradient.

</details>

**Q29 (single).** `nn.ConvTranspose2d(4, 2, kernel_size=3, stride=2, padding=1)` applied to an $8\times8$ input gives

- (A) $16\times16$
- (B) $15\times15$
- (C) $17\times17$
- (D) $8\times8$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(8-1)\cdot2-2\cdot1+(3-1)+0+1=14-2+2+1=15$.

- (A) Would need `output_padding=1`.
- (B) Correct.
- (C) Forgets to subtract the padding twice.
- (D) Transposed conv with stride 2 upsamples.

</details>

**Q30 (single).** The weight of `nn.ConvTranspose2d(16, 8, 3)` has shape

- (A) `(8, 16, 3, 3)`
- (B) `(16, 8, 3, 3)`
- (C) `(16, 8, 9)`
- (D) `(8, 16, 9)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(C_\text{in}, C_\text{out}/g, k, k)$ — in and out swapped relative to `Conv2d`, because it is the transpose of a conv from 8 to 16 channels.

- (A) That is the `Conv2d(16, 8, 3)` layout.
- (B) Correct.
- (C), (D) Kernels are stored 2D, not flattened.

</details>

**Q31 (multiple — select all that apply).** A stride-2 encoder maps $9\times9$ to $5\times5$; the decoder `ConvTranspose2d(…, 3, stride=2, padding=1)` returns $9\times9$. With a $10\times10$ input the decoder still returns $9\times9$. Which fixes restore $10\times10$?

- (A) `output_padding=1` in the transposed conv
- (B) Calling the transposed conv with `output_size=[10, 10]`
- (C) Increasing `padding` to 2
- (D) Following with `F.interpolate(size=(10, 10))`
- (E) Cropping or padding the skip connection instead

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: adds one row/column on the bottom/right side.
- (B) Correct: `forward(input, output_size=...)` computes the needed output padding (Section 13.3 printed 10).
- (C) More padding *shrinks* a transposed conv's output ($-2p$).
- (D) Correct, a resizing workaround (changes values by interpolation).
- (E) Correct: matching the skip tensor's size is the classic U-Net crop solution.

</details>

**Q32 (single).** Why does a transposed conv with $k=3$, $s=2$ produce checkerboard patterns from a constant input?

- (A) Because its weights are initialised randomly
- (B) Because output pixels receive different numbers of overlapping kernel contributions when $k$ is not divisible by $s$
- (C) Because of float round-off
- (D) Because transposed convs ignore bias

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 13.3 printed counts 1, 2 and 4 in a periodic pattern for an all-ones kernel.

- (A) The pattern appears even with constant weights.
- (B) Correct (Odena et al., 2016).
- (C) The effect is order-one, not round-off.
- (D) Transposed convs have a bias by default; bias is uniform and cannot create a pattern.

</details>

**Q33 (multiple — select all that apply).** Which upsampling choices avoid the checkerboard artefact of Q32?

- (A) Transposed conv with $k=4,s=2,p=1$
- (B) Nearest-neighbour `F.interpolate(scale_factor=2)` followed by a $3\times3$ conv
- (C) Transposed conv with $k=3,s=2$
- (D) Pixel shuffle (`nn.PixelShuffle(2)`) after a conv to $4C$ channels, initialised to behave like nearest upsampling (ICNR)
- (E) Transposed conv with $k=2,s=2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: $k$ divisible by $s$ gives uniform overlap (2 per pixel in each direction).
- (B) Correct: "resize-convolution".
- (C) This is the problematic configuration.
- (D) Correct with ICNR initialisation; naive pixel shuffle can also produce checkerboards.
- (E) Correct: no overlap at all, each output pixel gets exactly one contribution.

</details>

**Q34 (single).** The adjoint identity checked in Section 13.3 was

- (A) $\langle Ax, Ax\rangle=\langle x,x\rangle$
- (B) $\langle Ax, g\rangle=\langle x, A^\top g\rangle$
- (C) $A^\top A=I$
- (D) $\|A\|=1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Both sides printed −36.0486 in our run, confirming `conv_transpose2d` is the adjoint of `conv2d`.

- (A) Would mean convolution preserves norms, false in general.
- (B) Correct, the definition of the transpose.
- (C) Convolution is not orthogonal; a transposed conv does not invert a conv.
- (D) Convolution norms depend on the kernel.

</details>

**Q35 (multiple — select all that apply).** The gradient of the loss with respect to a conv *bias* $b_o$ is

- (A) $\sum_{n,i,j} g_{n,o,i,j}$
- (B) $g_{0,o,0,0}$
- (C) `g.sum(dim=(0, 2, 3))` for `g` of shape $(N, C_\text{out}, H, W)$
- (D) zero, because biases do not affect the loss

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.** The bias is added at every position of every sample, so its gradient sums over batch and space.

- (A) Correct.
- (B) Only one position would be counted.
- (C) Correct: the code form of (A).
- (D) Biases do affect the loss unless a normalisation layer follows (Q18).

</details>

**Q36 (multiple — select all that apply).** Which statements about `ConvTranspose2d` are true?

- (A) It is the inverse of `Conv2d` with the same weight
- (B) It is the gradient (adjoint) of `Conv2d` with respect to its input
- (C) It is commonly used for learned upsampling in decoders and GAN generators
- (D) It restores the shape but generally not the values of the input of a matching `Conv2d`
- (E) Its weight shape starts with `in_channels`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C, D, E.**

- (A) It is the transpose, not the inverse; $A^\top A\ne I$.
- (B) Correct.
- (C) Correct.
- (D) Correct.
- (E) Correct: $(C_\text{in}, C_\text{out}/g, k, k)$.

</details>

---

## Part D — Groups, depthwise, separable and 1×1 convolutions (Q37–Q46)

**Q37 (single).** How many parameters does `nn.Conv2d(64, 128, 3, groups=4, bias=False)` have?

- (A) 73,728
- (B) 18,432
- (C) 4,608
- (D) 294,912

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $128\cdot(64/4)\cdot9=18{,}432$ (printed in Section 13.4).

- (A) The `groups=1` count.
- (B) Correct.
- (C) Divides by the group count twice.
- (D) Multiplies instead of divides.

</details>

**Q38 (single).** A depthwise convolution over 32 channels is

- (A) `nn.Conv2d(32, 32, 3, padding=1, groups=1)`
- (B) `nn.Conv2d(32, 32, 3, padding=1, groups=32)`
- (C) `nn.Conv2d(32, 1, 3, padding=1)`
- (D) `nn.Conv2d(32, 32, 1)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `groups=in_channels` gives each channel its own kernel, without mixing channels.

- (A) A standard conv mixes all channels.
- (B) Correct.
- (C) Collapses all channels into one map.
- (D) A pointwise conv mixes channels and has no spatial extent.

</details>

**Q39 (single).** The parameter ratio (separable/standard) for $k\times k$ kernels and $C_\text{out}$ output channels is

- (A) $1/k^2$
- (B) $1/C_\text{out}+1/k^2$
- (C) $1/C_\text{out}$
- (D) $k^2/C_\text{out}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(C_\text{in}k^2+C_\text{in}C_\text{out})/(C_\text{in}C_\text{out}k^2)=1/C_\text{out}+1/k^2$.

- (A) Ignores the pointwise part.
- (B) Correct.
- (C) Ignores the pointwise part's dominant contribution.
- (D) Has no derivation behind it.

</details>

**Q40 (multiple — select all that apply).** Which are equivalent to `nn.Conv2d(C, D, 1)` applied to `x` of shape $(N,C,H,W)$, up to round-off?

- (A) `nn.Linear(C, D)` applied to `x.permute(0, 2, 3, 1)`, then permuted back, with the same weights
- (B) `torch.einsum("dc,nchw->ndhw", W, x) + b[:, None, None]` with `W = conv.weight.view(D, C)`
- (C) `nn.Linear(H * W, D)` applied to `x.flatten(2)`
- (D) A grouped conv with `groups=C`
- (E) `(W @ x.flatten(2)).view(N, D, H, W) + b[:, None, None]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Correct (verified `True` in Section 13.4).
- (B) Correct: contracts over channels at each pixel.
- (C) Mixes spatial positions, not channels.
- (D) Prevents channel mixing.
- (E) Correct: $(D,C)$ @ $(N,C,HW)$ broadcasts to $(N,D,HW)$ (note: in this expression `W` the weight shadows `W` the width; in real code use distinct names).

</details>

**Q41 (single).** Why can a depthwise-separable conv with 8× fewer FLOPs run only 2–3× faster on a GPU?

- (A) GPUs cannot run grouped convolutions
- (B) Depthwise convs have low arithmetic intensity and are memory-bandwidth bound
- (C) PyTorch converts them to dense convs internally
- (D) FLOP counts are always wrong

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Few FLOPs per byte loaded means the kernel waits on memory, not arithmetic.

- (A) They run fine, just not at peak throughput.
- (B) Correct.
- (C) No such conversion happens.
- (D) The FLOP counts are right; they just do not predict time for memory-bound ops.

</details>

**Q42 (multiple — select all that apply).** Which constraints apply to `nn.Conv2d(cin, cout, k, groups=g)`?

- (A) `cin % g == 0`
- (B) `cout % g == 0`
- (C) `k % g == 0`
- (D) `g <= cin`
- (E) `cout >= cin`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: otherwise `ValueError: in_channels must be divisible by groups`.
- (B) Correct: `out_channels must be divisible by groups`.
- (C) The kernel size is unrelated to groups.
- (D) Correct: implied by (A) with positive channel counts.
- (E) Depthwise multipliers allow `cout = m*cin`, but `cout < cin` with groups dividing both is also allowed (e.g. `Conv2d(8, 4, 3, groups=4)`).

</details>

**Q43 (single).** In `y = grouped_conv(x)` with `groups=4`, output channels 0–31 (of 128) depend on

- (A) all 64 input channels
- (B) input channels 0–15
- (C) input channels 0–31
- (D) input channels 48–63

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With 64 inputs and 4 groups, group 0 is input channels 0–15 and output channels 0–31.

- (A) That would be `groups=1`.
- (B) Correct (the split-and-concatenate check of Section 13.4).
- (C) Confuses input and output channel blocks.
- (D) That is group 3's input.

</details>

**Q44 (single).** A Bottleneck block uses $1\times1$ convs mainly to

- (A) add spatial context
- (B) reduce and then restore the channel count around the expensive $3\times3$ conv
- (C) replace BatchNorm
- (D) downsample the image

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The $3\times3$ conv then works on a quarter of the channels.

- (A) A $1\times1$ conv sees one pixel.
- (B) Correct.
- (C) BN is still used after each conv.
- (D) Only with stride 2 on the shortcut, and that is a secondary role.

</details>

**Q45 (multiple — select all that apply).** MACs of `nn.Conv2d(64, 64, 3, padding=1)` on one $56\times56$ input. Which statements are correct?

- (A) MACs $=64\cdot64\cdot9\cdot56\cdot56=115{,}605{,}504$
- (B) FLOPs are about twice the MACs
- (C) MACs are independent of the image size
- (D) With `groups=64` the MACs drop by a factor 64
- (E) With `stride=2` the MACs drop by about a factor 4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: (weights) × (output pixels).
- (B) Correct: one multiply and one add per MAC.
- (C) Conv cost scales with the number of output pixels.
- (D) Correct: weights drop by 64 and output size is unchanged.
- (E) Correct: $28\times28$ outputs instead of $56\times56$.

</details>

**Q46 (single).** ConvNeXt affords $7\times7$ kernels mainly because

- (A) they are depthwise, so cost grows with $C k^2$ rather than $C^2 k^2$
- (B) $7\times7$ convs are cheaper than $3\times3$ on GPUs
- (C) it uses FFT convolution
- (D) it uses fewer channels than ResNet

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: a $7\times7$ depthwise conv is far cheaper than the pointwise MLP that follows it.
- (B) Larger kernels cost more.
- (C) ConvNeXt uses ordinary (direct) convolutions.
- (D) ConvNeXt-T has widths 96–768, comparable to ResNet-50's internal widths.

</details>

---

## Part E — Pooling (Q47–Q56)

**Q47 (multiple — select all that apply).** The default `stride` of `nn.MaxPool2d(3)` is

- (A) 1
- (B) 3
- (C) 2
- (D) equal to `kernel_size`, so windows do not overlap

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** For pooling, `stride` defaults to `kernel_size` (the stored attribute is 3).

- (A) That is the convolution default.
- (B) Correct.
- (C) Only if passed explicitly.
- (D) Correct: the argument default is `None`, interpreted as `kernel_size`.

</details>

**Q48 (single).** Output size of `nn.MaxPool2d(3, stride=2, padding=1)` on a $112\times112$ input?

- (A) 56
- (B) 55
- (C) 57
- (D) 112

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $\lfloor(112+2-3)/2\rfloor+1=55+1=56$ — the ResNet stem pool.

- (A) Correct.
- (B) Forgets the $+1$ or the padding.
- (C) Uses ceiling incorrectly.
- (D) Ignores the stride.

</details>

**Q49 (single).** For `x = torch.arange(1., 26.).view(1, 1, 5, 5)`, what is `nn.MaxPool2d(2, ceil_mode=True)(x).shape`?

- (A) `(1, 1, 2, 2)`
- (B) `(1, 1, 3, 3)`
- (C) `(1, 1, 4, 4)`
- (D) `(1, 1, 2, 3)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\lceil(5-2)/2\rceil+1=2+1=3$; the last window covers only row/column 4.

- (A) The floor-mode result.
- (B) Correct (Section 13.5 printed a $3\times3$ result).
- (C) Would need stride 1.
- (D) Both axes are equal here.

</details>

**Q50 (multiple — select all that apply).** Which statements about the gradient of max pooling are true?

- (A) It is non-zero only at positions that were the maximum of some window
- (B) It is spread uniformly over each window
- (C) A pixel that is the maximum of two overlapping windows receives the sum of both upstream gradients
- (D) It is the same as the gradient of average pooling
- (E) Max pooling has no learnable parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Correct (the printed gradient had ones only at the four argmax positions).
- (B) That describes average pooling.
- (C) Correct: gradients from overlapping windows accumulate (Exercise 13.5 relies on `fold` summing).
- (D) Different operations, different gradients.
- (E) Correct: pooling is a fixed function.

</details>

**Q51 (single).** `nn.AdaptiveAvgPool1d(3)` on `[0, 1, 2, 3, 4, 5, 6]` returns

- (A) `[1., 3., 5.]`
- (B) `[1., 3.5, 5.5]`
- (C) `[0.5, 3., 5.5]`
- (D) `[1., 4., 6.]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Bins: $[\lfloor0\rfloor,\lceil7/3\rceil)=[0,3)$, $[\lfloor7/3\rfloor,\lceil14/3\rceil)=[2,5)$, $[\lfloor14/3\rfloor,7)=[4,7)$; means 1, 3, 5.

- (A) Correct (printed in Section 13.5).
- (B), (C) Assume non-overlapping bins of unequal sizes.
- (D) Takes bin maxima or wrong bins.

</details>

**Q52 (multiple — select all that apply).** Which are advantages of global average pooling over flatten + large linear layer?

- (A) Accepts any input resolution
- (B) Far fewer parameters
- (C) Built-in translation invariance of the pooled features
- (D) Preserves the exact location of features
- (E) Acts as a structural regulariser against overfitting

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: output is always $(N,C)$ (shapes for 7, 13, 32 were identical).
- (B) Correct.
- (C) Correct.
- (D) GAP discards location — the opposite.
- (E) Correct, as argued in Network-in-Network.

</details>

**Q53 (single).** With `nn.AvgPool2d(3, stride=1, padding=1)` (default arguments otherwise) on an all-ones $3\times3$ image, the top-left output is

- (A) 1.0
- (B) 4/9 ≈ 0.4444
- (C) 0.0
- (D) 1/9

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `count_include_pad=True` by default: 4 real ones and 5 padded zeros are averaged over 9.

- (A) This is the result with `count_include_pad=False`.
- (B) Correct.
- (C) There are real ones in the window.
- (D) More than one real pixel is in the window.

</details>

**Q54 (single).** `pool = nn.MaxPool2d(2, return_indices=True)`; what does `pool(x)` return?

- (A) A tensor of maxima
- (B) A tuple `(maxima, indices)` with flat indices into each $H\times W$ plane
- (C) A tuple `(indices, maxima)`
- (D) Indices only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The indices index the flattened spatial plane of the input (6, 8, 16, 18 for our $5\times5$ example) and are consumed by `nn.MaxUnpool2d`.

- (A) Without `return_indices` that would be right.
- (B) Correct.
- (C) Wrong order.
- (D) The maxima are always returned.

</details>

**Q55 (multiple — select all that apply).** In which situations is a strided conv preferable to max pooling for downsampling?

- (A) When you want the downsampling to be learned
- (B) When quantitative intensities (e.g. densities, counts) must be preserved rather than only peaks
- (C) When you need zero parameters in that layer
- (D) In modern all-convolutional architectures
- (E) When the downsampling must be exactly equivariant to 1-pixel shifts

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: it is a learned linear map.
- (B) Correct: max pooling keeps only the largest value in each window.
- (C) Max pooling has zero parameters; the strided conv does not.
- (D) Correct.
- (E) Neither is equivariant to odd shifts (Q6).

</details>

**Q56 (single).** `nn.LPPool2d(p, k)` with $p\to\infty$ behaves like

- (A) average pooling
- (B) max pooling (of absolute values)
- (C) sum pooling
- (D) min pooling

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $(\sum|x|^p)^{1/p}\to\max|x|$ as $p\to\infty$.

- (A) $p=1$ gives a sum (average up to scale), not $p\to\infty$.
- (B) Correct.
- (C) That is $p=1$.
- (D) The $p$-norm is dominated by the largest entries, not the smallest.

</details>

---

## Part F — Receptive fields (Q57–Q64)

**Q57 (single).** Receptive field of three stacked stride-1 $3\times3$ convs?

- (A) 3
- (B) 7
- (C) 9
- (D) 27

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $r=1+2+2+2=7$.

- (A) A single layer.
- (B) Correct.
- (C) Multiplies $3\cdot3$.
- (D) $3^3$, confusing growth with a product.

</details>

**Q58 (single).** Layers: conv3 stride 2, conv3 stride 2, conv3 stride 1. Receptive field of the last layer?

- (A) 7
- (B) 11
- (C) 15
- (D) 9

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $r=1+2\cdot1=3$ ($j=2$); $r=3+2\cdot2=7$ ($j=4$); $r=7+2\cdot4=15$.

- (A) Ignores the strides.
- (B) Uses only one stride.
- (C) Correct.
- (D) Has no consistent derivation.

</details>

**Q59 (multiple — select all that apply).** Two stacked $3\times3$ convs versus one $5\times5$ conv (same $C$ in and out, no bias):

- (A) Same receptive field
- (B) Fewer parameters: $18C^2$ vs $25C^2$
- (C) One more non-linearity
- (D) Exactly the same function class
- (E) Lower FLOPs at the same resolution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: both 5.
- (B) Correct.
- (C) Correct, if a non-linearity sits between them.
- (D) With a non-linearity the classes differ; even without, a product of two $3\times3$ kernels is a restricted (rank-constrained) set of $5\times5$ kernels when $C$ is small.
- (E) Correct: FLOPs scale like the parameter count here.

</details>

**Q60 (single).** How does Section 13.6 *measure* a receptive field?

- (A) By counting parameters
- (B) By back-propagating from one output unit and finding the input pixels with non-zero gradient
- (C) By applying the network to a black image
- (D) By computing the FFT of the kernels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Parameter count says nothing about spatial extent.
- (B) Correct; positive constant weights avoid accidental cancellations.
- (C) A black image gives no positional information.
- (D) Spectra of kernels do not give the support of the composed map directly.

</details>

**Q61 (single).** The effective receptive field of $L$ stacked random $3\times3$ convs grows approximately like

- (A) $L$
- (B) $\sqrt L$
- (C) $2^L$
- (D) it is constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The gradient profile is an $L$-fold convolution of kernel profiles, which by the central limit theorem is Gaussian with variance $\propto L$ (Luo et al., 2016; Exercise 13.6).

- (A) That is the *theoretical* RF ($2L+1$).
- (B) Correct.
- (C) Exponential growth needs exponentially increasing dilation.
- (D) It grows with depth.

</details>

**Q62 (multiple — select all that apply).** Which design choices enlarge the receptive field of a CNN?

- (A) Early stride-2 layers
- (B) Dilated convolutions
- (C) Larger kernels
- (D) More $1\times1$ convolutions
- (E) Pooling layers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: strides multiply the jump of every later layer.
- (B) Correct.
- (C) Correct.
- (D) $1\times1$ convs add nothing to the receptive field.
- (E) Correct: pooling windows add to it and strides multiply later growth.

</details>

**Q63 (single).** For the ResNet stem ($7\times7$ stride 2, then $3\times3$ max-pool stride 2), the jump after the stem is

- (A) 2
- (B) 4
- (C) 7
- (D) 11

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $j=2\cdot2=4$ (and RF 11, as printed).

- (A) Only one stride counted.
- (B) Correct.
- (C) The kernel size.
- (D) The receptive field, not the jump.

</details>

**Q64 (multiple — select all that apply).** You classify Ising configurations near $T_c$ where the correlation length is about 8 sites, using a CNN on $32\times32$ lattices. Which statements are sensible?

- (A) The last conv layer's receptive field should exceed a few correlation lengths before global pooling
- (B) A single $3\times3$ conv followed by global average pooling can compute any order parameter
- (C) Circular padding is appropriate
- (D) Dilations or downsampling help reach a large receptive field cheaply
- (E) Receptive field is irrelevant because global pooling sees the whole lattice

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: features must capture correlations over the relevant length.
- (B) GAP of local features can compute local averages such as $|m|$-like quantities, but not arbitrary non-local order parameters (e.g. ones built from long-range correlations).
- (C) Correct: periodic boundary conditions.
- (D) Correct.
- (E) GAP only averages local features; each feature still only sees its receptive field.

</details>

---

## Part G — Training a CNN, BatchNorm and memory format (Q65–Q72)

**Q65 (single).** Why did a linear model on raw pixels fail on the synthetic shapes dataset while the CNN succeeded?

- (A) The linear model had too few parameters
- (B) The class depends on the spatial arrangement of pixels at random positions, which a fixed linear template cannot capture
- (C) The linear model was trained with the wrong loss
- (D) The data was not normalised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A linear classifier assigns a fixed weight to each pixel position, but shapes move around; recognising a shape needs local pattern detection plus pooling.

- (A) It had 4,100 parameters, enough to fit templates, but templates do not work for moving shapes.
- (B) Correct.
- (C) Both used cross-entropy.
- (D) Both saw the same data.

</details>

**Q66 (multiple — select all that apply).** A CNN with BatchNorm gives very different test accuracy depending on the test batch size. Possible causes:

- (A) `model.eval()` was not called
- (B) The test set is shuffled
- (C) BN uses batch statistics in training mode
- (D) Running statistics were updated with test data because the model was left in train mode
- (E) The model has too many parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: the root cause.
- (B) Shuffling does not change per-example predictions in eval mode.
- (C) Correct: in train mode each prediction depends on the other examples in the batch.
- (D) Correct: a side effect of forgetting `eval()`.
- (E) Model size does not create batch-size dependence.

</details>

**Q67 (single).** Which in-place ReLU is safe?

- (A) `nn.ReLU(inplace=True)` directly after `torch.sigmoid`
- (B) `nn.ReLU(inplace=True)` directly after a `BatchNorm2d`
- (C) `nn.ReLU(inplace=True)` applied to a leaf tensor that requires grad
- (D) None of them

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** BN's backward does not need its own output, so overwriting it is allowed.

- (A) Sigmoid's backward uses its output $\sigma(1-\sigma)$; modifying it in place raises a version-counter `RuntimeError`.
- (B) Correct (the pattern used in ResNets).
- (C) In-place operations on a leaf that requires grad raise an error.
- (D) (B) is safe.

</details>

**Q68 (single).** After `x.to(memory_format=torch.channels_last)` on a tensor of shape `(8, 3, 32, 32)`, what changes?

- (A) The shape becomes `(8, 32, 32, 3)`
- (B) Only the strides, to `(3072, 1, 96, 3)`
- (C) The values are permuted
- (D) Nothing; it is a no-op on CPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The logical NCHW shape is unchanged; channels become the fastest-varying dimension in memory.

- (A) The shape stays NCHW; that is what makes the change transparent to code.
- (B) Correct (printed in Section 13.7).
- (C) Element `x[n,c,h,w]` is unchanged.
- (D) The memory layout changes on every device; whether it is faster depends on the backend.

</details>

**Q69 (multiple — select all that apply).** In the training loop of Section 13.7, which lines are essential for correctness?

- (A) `opt.zero_grad(set_to_none=True)` before `backward()`
- (B) `model.train()` at the start of each epoch, because `accuracy()` switches to eval mode
- (C) `torch.no_grad()` in the evaluation function
- (D) `time.time()` to measure duration
- (E) `sched.step()` after each `opt.step()` for a per-step schedule such as OneCycle

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A) Correct: otherwise gradients accumulate across steps.
- (B) Correct: without it, all epochs after the first evaluation would train with BN in eval mode.
- (C) Saves memory and time but does not change results; it is good practice rather than essential for correctness.
- (D) Diagnostics only.
- (E) Correct for OneCycle: it is defined per step and raises an error if stepped more than `total_steps` times or behaves wrongly if stepped per epoch.

</details>

**Q70 (single).** Inputs are raw 0–255 pixel values instead of normalised values. The most likely effect on a CNN trained with Adam and BatchNorm after the first conv is

- (A) the model cannot learn at all
- (B) training is slower/less stable, mainly in the first layer, although BN rescales later activations
- (C) nothing at all, because BN normalises the input
- (D) the loss becomes NaN immediately in every case

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The first conv's pre-activations are huge, its gradients scale with the inputs, and the effective learning rate of the first layer is mismatched; BN after it partly compensates.

- (A) It usually still learns, just worse.
- (B) Correct.
- (C) BN normalises the conv's *output*, not the raw input, and the first layer's weight gradients are still affected.
- (D) NaNs are possible but not guaranteed.

</details>

**Q71 (multiple — select all that apply).** Which statements about BatchNorm in CNNs are true?

- (A) `BatchNorm2d(C)` normalises over $(N,H,W)$ for each channel
- (B) It has $2C$ learnable parameters and $2C$ running statistics plus a counter
- (C) It behaves identically in train and eval mode
- (D) With batch size 1 and $1\times1$ spatial maps in training mode it raises an error
- (E) Its running statistics are updated by the optimizer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: $\gamma,\beta$; `running_mean`, `running_var`, `num_batches_tracked`.
- (C) Train uses batch statistics, eval uses running ones.
- (D) Correct: "Expected more than 1 value per channel when training".
- (E) Running statistics are buffers updated during the forward pass.

</details>

**Q72 (single).** The OneCycle schedule in Section 13.7 was added mainly to

- (A) make each epoch faster
- (B) end training with a small learning rate, so that the final weights and BN running statistics are stable when evaluated
- (C) replace weight decay
- (D) make the model deterministic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With a constant high LR, weights keep moving and BN running averages lag behind them, so eval-mode accuracy can fluctuate from epoch to epoch; annealing the LR removes most of this.

- (A) Schedules do not change the cost per step.
- (B) Correct.
- (C) Weight decay was still used (AdamW).
- (D) Determinism comes from seeding.

</details>

---

## Part H — Residual networks (Q73–Q82)

**Q73 (single).** The parameter count of ResNet-18 (ImageNet, 1000 classes) is

- (A) 11,689,512
- (B) 25,557,032
- (C) 21,797,672
- (D) 60,192,808

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct, matched by our implementation.
- (B) ResNet-50.
- (C) ResNet-34.
- (D) ResNet-152.

</details>

**Q74 (single).** What problem did residual connections originally address?

- (A) Overfitting of deep networks
- (B) Deeper plain networks having *higher training* error (degradation/optimisation difficulty)
- (C) Slow inference
- (D) Lack of translation equivariance

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** He et al. observed that a 56-layer plain net trained worse than a 20-layer one on the training set.

- (A) Overfitting would show as low training and high test error.
- (B) Correct.
- (C) Residual connections add a little compute.
- (D) Residual blocks are as equivariant as plain convs.

</details>

**Q75 (multiple — select all that apply).** In the pre-activation ResNet, $x_L=x_l+\sum_{i=l}^{L-1}\mathcal F(x_i)$. Which consequences follow?

- (A) $\partial\mathcal L/\partial x_l$ contains the term $\partial\mathcal L/\partial x_L$ unmodified by any weight matrix
- (B) Gradients cannot vanish multiplicatively through the identity path
- (C) The network must have fewer parameters than a plain one
- (D) A block that should do nothing only needs $\mathcal F\to0$
- (E) The network is linear

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the "1" in $1+\partial(\sum\mathcal F)/\partial x_l$.
- (B) Correct.
- (C) The parameter count is the same as the plain net with the same layers (plus projections).
- (D) Correct, which is easy to learn.
- (E) $\mathcal F$ contains non-linearities.

</details>

**Q76 (single).** In Worked example 13.12.2, what happened to the first-layer gradient of the 30-layer *plain* network at initialisation?

- (A) It exploded
- (B) It was orders of magnitude smaller than in the residual network
- (C) It was identical to the residual network's
- (D) It was exactly zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The backward signal is multiplied by a sub-unit gain at each of 30 layers and collapses; the residual network's identity path keeps it large.

- (A) With PyTorch's default conv init the gain per layer is below one, so it vanishes rather than explodes.
- (B) Correct (compare the printed norms in the worked example).
- (C) The identity path changes the gradient dramatically.
- (D) Small but not exactly zero.

</details>

**Q77 (single).** When does a ResNet BasicBlock need a projection shortcut (`downsample`)?

- (A) Always
- (B) When the stride is not 1 or the channel count changes
- (C) Only in the first block of the network
- (D) Never; the identity always works

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The shortcut must match the residual branch's output shape to be added.

- (A) Identity shortcuts are used whenever shapes match (most blocks).
- (B) Correct.
- (C) In ResNet-18 the first block of `layer1` needs none (64→64, stride 1); the first blocks of layers 2–4 do.
- (D) Shapes must match for addition.

</details>

**Q78 (multiple — select all that apply).** Which statements about the Bottleneck block (ResNet-50) are true?

- (A) It is $1\times1$ reduce → $3\times3$ → $1\times1$ expand
- (B) The expansion factor is 4
- (C) In "ResNet v1.5" the stride sits on the $3\times3$ conv
- (D) Its output has the same number of channels as its middle conv
- (E) ResNet-50's final feature vector has 2048 entries

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct (the original v1 put it on the first $1\times1$).
- (D) The output has $4\times$ the middle width.
- (E) Correct: $512\cdot4$.

</details>

**Q79 (multiple — select all that apply).** What does `zero_init_residual=True` do?

- (A) Initialises all conv weights to zero
- (B) Sets $\gamma=0$ in the last BN of each residual branch, so each block starts as (ReLU of) the identity
- (C) Removes the shortcuts
- (D) Makes every residual branch output zero at initialisation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** The residual branch outputs zero at initialisation; the printed check showed the block returning its non-negative input unchanged.

- (A) All-zero weights would give no learning signal.
- (B) Correct (Goyal et al., 2017).
- (C) Shortcuts are what make it work.
- (D) Correct: with $\gamma=0$ the branch's last BN outputs $\beta=0$, so the block adds nothing until training moves $\gamma$.

</details>

**Q80 (single).** Feature-map sizes after the stem and the four stages of ResNet-18 for a $224\times224$ input are

- (A) 112, 56, 28, 14, 7
- (B) 56, 56, 28, 14, 7
- (C) 56, 28, 14, 7, 4
- (D) 224, 112, 56, 28, 14

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The stem reduces $224\to112\to56$; `layer1` keeps 56; layers 2–4 halve to 28, 14, 7.

- (A) Forgets the stem's max-pool.
- (B) Correct (printed in Section 13.8).
- (C) `layer1` does not downsample.
- (D) Ignores the stem.

</details>

**Q81 (multiple — select all that apply).** Why match torchvision's module *names* when re-implementing ResNet?

- (A) So a reference `state_dict` loads with `load_state_dict`
- (B) So the parameter count is correct
- (C) To make bugs visible: missing/unexpected keys and shape mismatches point to the wrong layer
- (D) Because PyTorch requires these names
- (E) To compare intermediate activations layer by layer with the reference

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (A) Correct.
- (B) Names do not affect the count; architecture does.
- (C) Correct.
- (D) Any names work for your own model.
- (E) Correct: identical names make side-by-side debugging easy.

</details>

**Q82 (single).** Why do CIFAR-style ResNets use a $3\times3$ stride-1 stem without max-pool?

- (A) To reduce parameters
- (B) Because the ImageNet stem would shrink $32\times32$ inputs to $8\times8$ immediately, discarding too much resolution
- (C) Because $7\times7$ convs are not supported on small images
- (D) To make the network equivariant to rotations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The parameter saving is tiny.
- (B) Correct.
- (C) $7\times7$ convs work on any image of at least that size.
- (D) Stem choice does not create rotation equivariance.

</details>

---

## Part I — Modern blocks, 1D and 3D convolutions (Q83–Q88)

**Q83 (single).** How many parameters does the SE block `SE(32, r=4)` from Section 13.9 have?

- (A) 512
- (B) 552
- (C) 264
- (D) 1,024

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `Linear(32, 8)`: $256+8=264$; `Linear(8, 32)`: $256+32=288$; total 552.

- (A) Forgets both biases.
- (B) Correct.
- (C) Only the first linear layer.
- (D) Has no derivation.

</details>

**Q84 (multiple — select all that apply).** Which design elements does a ConvNeXt block use?

- (A) $7\times7$ depthwise convolution
- (B) LayerNorm over channels
- (C) Inverted bottleneck MLP with expansion 4 and GELU
- (D) Layer scale initialised to a small value
- (E) Max pooling inside every block

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct, as implemented in Section 13.9 (layer scale $10^{-6}$, so the block starts near the identity).
- (E) Downsampling happens in separate layers between stages, not with pooling inside blocks.

</details>

**Q85 (single).** In the causal TCN of Section 13.9 (kernel 3, dilations 1, 2, 4), the output at $t=20$ depends on inputs

- (A) 6 to 20
- (B) 14 to 26
- (C) 0 to 40
- (D) 18 to 20

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Receptive field $1+2(1+2+4)=15$, all in the past: $20-14=6$ to 20.

- (A) Correct.
- (B) Centred (non-causal) padding would include the future.
- (C) The receptive field is finite.
- (D) That is a single layer with kernel 3.

</details>

**Q86 (multiple — select all that apply).** Which statements about `nn.Conv1d` and `nn.Conv3d` are true?

- (A) `Conv1d` expects $(N, C, L)$
- (B) `Conv3d` expects $(N, C, D, H, W)$
- (C) `Conv3d(1, 8, 3)` has weight shape $(8, 1, 3, 3, 3)$
- (D) A 1D conv cannot be causal
- (E) The cost of a $k\times k\times k$ conv grows as $k^3$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct.
- (B) Correct.
- (C) Correct (printed in Section 13.9).
- (D) Left-only padding makes it causal.
- (E) Correct.

</details>

**Q87 (single).** In Worked example 13.12.4 the models were trained on spectra shifted by at most 1° and tested on shifts up to 4°. Which model generalised best, and why?

- (A) The MLP, because it has the most parameters
- (B) The CNN with global max pooling, because its filters detect peak *spacings* and global pooling makes the decision independent of where the pattern sits
- (C) The CNN pooling to 8 bins, because it keeps the most position information
- (D) All three equally, since all were perfect on in-distribution data

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Accuracies under the larger shifts were about 0.51 (MLP), 0.90 (CNN, 8 bins) and 0.997 (CNN, global pool).

- (A) The MLP learned absolute pixel positions and collapsed to chance-like accuracy under shifts.
- (B) Correct: the right amount of built-in invariance for a common shift.
- (C) Keeping position information is exactly what hurts when positions move.
- (D) In-distribution accuracy did not predict out-of-distribution behaviour.

</details>

**Q88 (single).** A WaveNet-style stack uses kernel 2 with dilations $1,2,4,\dots,512$ (10 layers). Its receptive field is

- (A) 11
- (B) 512
- (C) 1024
- (D) 1023

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $r=1+\sum d_l(k-1)=1+(1+2+\dots+512)=1+1023=1024$.

- (A) Ignores dilation.
- (B) The largest dilation.
- (C) Correct.
- (D) Forgets the initial 1.

</details>

---

## Part J — Transfer learning (Q89–Q95)

**Q89 (single).** In feature extraction (linear probe), which parameters are trained?

- (A) All parameters
- (B) Only the new head
- (C) Only BatchNorm parameters
- (D) Only the first conv

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is full fine-tuning.
- (B) Correct.
- (C) Training only BN affine parameters is a separate (and interesting) parameter-efficient method, not a linear probe.
- (D) Not a standard recipe.

</details>

**Q90 (multiple — select all that apply).** A backbone is frozen with `requires_grad_(False)` and the whole model is put in `train()` mode for training the head. Which statements are true?

- (A) Backbone weights do not change
- (B) BN running statistics in the backbone still change
- (C) Dropout in the backbone is active
- (D) The backbone behaves exactly as at pretraining-evaluation time
- (E) Calling `.eval()` on the backbone after `model.train()` fixes BN and Dropout behaviour

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: no gradients, no updates.
- (B) Correct (Exercise 13.10 printed `True`).
- (C) Correct: dropout depends on the `training` flag, not on `requires_grad`.
- (D) In train mode BN uses batch statistics and dropout is active, so the behaviour differs.
- (E) Correct, and it must be redone after every `model.train()`.

</details>

**Q91 (single).** Why use a smaller learning rate for the backbone than for the new head when fine-tuning?

- (A) The backbone has more parameters
- (B) Pretrained features are already good; large updates (driven by a random head) destroy them
- (C) PyTorch requires different learning rates per module
- (D) To save memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Parameter count is not the reason.
- (B) Correct ("catastrophic forgetting").
- (C) A single LR is allowed; param groups make different LRs possible.
- (D) The LR does not affect memory.

</details>

**Q92 (multiple — select all that apply).** You fine-tune an ImageNet ResNet on grey-scale micrographs. Which steps are appropriate?

- (A) Replicate the grey channel to 3 channels, or sum the first conv's weights over the input channels
- (B) Normalise with the statistics the backbone expects (or re-estimate BN statistics on the target data)
- (C) Replace the final `fc` layer to match the number of target classes
- (D) Feed raw 16-bit detector counts without scaling
- (E) Start with a few epochs of head-only training before unfreezing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: the first conv expects 3 channels.
- (B) Correct: preprocessing mismatch is a major failure mode; AdaBN-style re-estimation adapts to the new domain.
- (C) Correct.
- (D) Values in the thousands are far from the pretraining distribution.
- (E) Correct: avoids large destructive gradients from a random head.

</details>

**Q93 (single).** With AdamW, frozen parameters are accidentally passed to the optimizer but have `grad` equal to a zero tensor (not `None`). What happens to them?

- (A) Nothing, because their gradients are zero
- (B) Weight decay still shrinks them each step
- (C) They explode
- (D) AdamW raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** AdamW applies decoupled weight decay $\theta\leftarrow\theta-\eta\lambda\theta$ to every parameter whose `grad` is not `None`.

- (A) The decay term does not need a gradient. (Parameters with `grad=None` are skipped.)
- (B) Correct.
- (C) The Adam update with zero moments is zero; only decay acts.
- (D) No error is raised.

</details>

**Q94 (single).** In the CPU transfer experiment of Section 13.10, the *target* task was

- (A) classifying the four shapes again
- (B) counting how many shapes (1, 2 or 3) an image contains, with only 150 training images
- (C) segmenting shapes
- (D) detecting the Ising phase

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That was the source task.
- (B) Correct.
- (C) Segmentation was Worked example 13.12.3.
- (D) That was Worked example 13.12.1.

</details>

**Q95 (multiple — select all that apply).** Which torchvision facts are correct?

- (A) `resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` loads pretrained weights
- (B) `weights.transforms()` returns the matching preprocessing
- (C) ImageNet normalisation uses mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`
- (D) The final layer of torchvision's ResNet is called `fc`
- (E) `pretrained=True` is the recommended modern API

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) `pretrained=` is deprecated in favour of the `weights=` enum API.

</details>

---

## Part K — Looking inside CNNs (Q96–Q100)

**Q96 (single).** Grad-CAM weights each channel $k$ of the chosen feature map by

- (A) the channel's mean activation
- (B) the spatial average of $\partial y_c/\partial A^k$
- (C) the norm of the conv kernel producing it
- (D) a random weight

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\alpha_k=\frac1{hw}\sum_{ij}\partial y_c/\partial A^k_{ij}$; the map is $\mathrm{ReLU}(\sum_k\alpha_kA^k)$.

- (A) That would ignore the class.
- (B) Correct.
- (C) Kernel norms are not class-specific.
- (D) No.

</details>

**Q97 (multiple — select all that apply).** A forward hook stores `out` (not `out.detach()`) in a list for every batch during evaluation without `torch.no_grad()`. Which problems can arise?

- (A) Memory grows, because each stored tensor keeps its autograd graph alive
- (B) The model's outputs change
- (C) Hooks left registered keep firing in later code
- (D) The stored tensors cannot be used to plot feature maps
- (E) Gradients become wrong

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct: a classic memory leak ([Chapter 12](../chapters/12-debugging-profiling.md)).
- (B) A hook that returns `None` does not modify the output.
- (C) Correct: call `handle.remove()`.
- (D) They can be plotted after `.detach()`.
- (E) Storing tensors does not change gradients.

</details>

**Q98 (single).** In the Grad-CAM code, why is `out.register_hook(...)` called *inside* the forward hook?

- (A) Forward hooks cannot access outputs
- (B) To capture the gradient with respect to that intermediate activation during the backward pass
- (C) To modify the forward output
- (D) It is required for `register_forward_hook` to work

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A tensor hook on the activation receives $\partial y_c/\partial A$ when `backward` runs.

- (A) Forward hooks receive the output as an argument.
- (B) Correct. (`register_full_backward_hook` on the module is an alternative.)
- (C) The lambda returns `None`, so the gradient is unchanged.
- (D) Forward hooks work without it.

</details>

**Q99 (multiple — select all that apply).** Which statements about saliency methods are true?

- (A) The vanilla saliency map is $|\partial y_c/\partial x|$
- (B) SmoothGrad averages saliency maps over noisy copies of the input
- (C) Integrated Gradients integrates gradients along a path from a baseline
- (D) Convincing-looking saliency maps prove that the model is correct
- (E) Explanations should be validated, e.g. against planted ground truth or randomised-model sanity checks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct.
- (D) Adebayo et al. (2018) showed some methods produce similar maps for random networks.
- (E) Correct; Section 13.11 checked Grad-CAM against the planted cross.

</details>

**Q100 (multiple — select all that apply).** Grad-CAM's spatial resolution is set by

- (A) the input resolution
- (B) the resolution of the chosen feature-map layer (then upsampled)
- (C) the number of classes
- (D) the spatial size of the hooked activation `store["A"]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, D.** Our CAM was $16\times16$ (after one max-pool) and was bilinearly upsampled to $32\times32$.

- (A) Only after upsampling; the information content is that of the layer.
- (B) Correct.
- (C) Unrelated to spatial size.
- (D) Correct: the same statement in terms of the code.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can design, debug and re-implement CNN architectures from papers. |
| 75–89 | Solid: revisit the parts where you lost points and redo the related exercises. |
| 60–74 | Working knowledge: re-read Sections 13.2–13.8 and run every code block yourself. |
| below 60 | Start again from Section 13.1, with a Python session open next to the text. |
