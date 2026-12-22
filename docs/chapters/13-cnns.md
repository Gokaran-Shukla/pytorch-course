# Chapter 13 — Convolutional networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain why convolutions suit grid-structured data (locality, weight sharing, translation equivariance) and prove the equivariance numerically.
    2. Compute the output shape of any `Conv1d/2d/3d`, `ConvTranspose2d` and pooling layer from padding, stride, dilation and kernel size, and predict parameter counts and FLOPs.
    3. Implement convolution yourself (loops, `unfold`/im2col, matrix form) and explain how PyTorch computes its forward and backward passes.
    4. Use grouped, depthwise, separable, dilated and 1×1 convolutions, and choose between them on cost and accuracy grounds.
    5. Compute receptive fields analytically and measure them with autograd.
    6. Build ResNet-18 from scratch with exactly the reference parameter count, and train small CNNs end to end on CPU.
    7. Do transfer learning correctly: feature extraction, fine-tuning, BatchNorm handling, discriminative learning rates.
    8. Inspect what a CNN has learned with forward hooks, saliency maps and Grad-CAM, and apply CNNs to scientific grids (lattices, spectra, volumes).

**Prerequisites:** [Chapter 3](03-tensors-advanced.md) (strides, views, `unfold`), [Chapter 7](07-nn-module.md) (`nn.Module`), [Chapter 8](08-losses-optimizers.md) (losses and optimizers), [Chapter 10](10-training-loop.md) (the training loop), [Chapter 11](11-init-norm-regularization.md) (BatchNorm, initialization).

---

## 13.1 Why convolutions?

A colour image of size $3\times 224\times 224$ has 150,528 numbers. A fully connected layer mapping it to a hidden layer of the same size would need $150{,}528^2\approx 2.3\times 10^{10}$ weights — 90 GB in float32. Nobody does this, and not only because of memory: such a layer ignores everything we know about images. Three pieces of prior knowledge make convolution the natural layer for grid data.

1. **Locality.** Pixels that are close together are strongly correlated; an edge, a corner or a texture is a *local* pattern. So each output unit should look only at a small neighbourhood (its *receptive field*), say $3\times3$ pixels.
2. **Weight sharing (stationarity).** An edge detector that is useful in the top-left corner is equally useful in the bottom-right. So the same small set of weights (a *kernel* or *filter*) is applied at every position.
3. **Translation equivariance.** If the object moves, the feature map should move with it. Formally, with $T_s$ a shift by $s$ pixels and $f$ a convolution, $f(T_s x)=T_s f(x)$.

Weight sharing and locality together *are* convolution: a linear map that commutes with shifts must be a convolution (on a periodic domain this is an exact theorem — shift-commuting linear operators are diagonalised by the Fourier basis, and their action is pointwise multiplication in Fourier space, i.e. convolution in real space). Physicists recognise the same statement as "a translation-invariant Hamiltonian is diagonal in momentum space".

The 2D discrete operation that `nn.Conv2d` computes, for input $x$ of shape $(C_\text{in},H,W)$, kernel $w$ of shape $(C_\text{out},C_\text{in},k_H,k_W)$ and bias $b$, is
$$
y_{o,i,j}=b_o+\sum_{c=0}^{C_\text{in}-1}\sum_{u=0}^{k_H-1}\sum_{v=0}^{k_W-1}w_{o,c,u,v}\,x_{c,\;s i+d u-p,\;s j+d v-p},
$$
with stride $s$, dilation $d$ and zero padding $p$ (indices outside the image read as zero). Note the **plus** sign in $si+du$: deep-learning "convolution" is mathematically a *cross-correlation*; the kernel is not flipped. Since the kernel is learned, the distinction does not matter for learning, but it matters when you compare against `scipy.signal.convolve2d` (which flips) or `scipy.signal.correlate2d` (which does not).

The parameter savings are dramatic. A $3\times3$ convolution from 3 to 16 channels has $16\cdot3\cdot9+16=448$ parameters regardless of image size; the dense layer between the same $3\times32\times32$ and $16\times32\times32$ tensors would have about 50 million.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
conv = nn.Conv2d(3, 16, kernel_size=3, padding=1, padding_mode="circular")
dense = nn.Linear(3 * 32 * 32, 16 * 32 * 32)
print("conv params :", sum(p.numel() for p in conv.parameters()))
print("dense params:", sum(p.numel() for p in dense.parameters()))

# Translation equivariance: conv(shift(x)) == shift(conv(x))
x = torch.randn(1, 3, 32, 32)
shift = lambda t: torch.roll(t, shifts=(5, -7), dims=(2, 3))
with torch.no_grad():
    err_circ = (conv(shift(x)) - shift(conv(x))).abs().max().item()
    conv_zero = nn.Conv2d(3, 16, 3, padding=1)          # zero padding
    conv_zero.load_state_dict(conv.state_dict())
    diff = (conv_zero(shift(x)) - shift(conv_zero(x))).abs()
print(f"circular padding, max error : {err_circ:.2e}")
print(f"zero padding, max error     : {diff.max().item():.3f}")
print("zero padding, interior error:", diff[..., 8:-8, 8:-8].abs().max().item())
```

What you should see:

```text
conv params : 448
dense params: 50348032
circular padding, max error : 0.00e+00
zero padding, max error     : 1.396
zero padding, interior error: 0.0
```

With circular (periodic) padding the convolution is *exactly* shift-equivariant (the error is exactly zero: the shifted computation performs the same floating-point operations in the same order). With zero padding the equivariance breaks only near the borders, where the shifted image wraps around but the zero padding does not; in the interior the error is exactly zero. This is the first of many places where padding matters more than beginners expect: CNNs can and do learn absolute position from zero-padding artefacts.

!!! note "Equivariance vs invariance"
    Convolution layers are translation *equivariant*. A classifier should be translation *invariant* (a shifted cat is still a cat). CNNs obtain (approximate) invariance by ending with a global pooling over all positions. Strided convolutions and pooling break exact equivariance (a 1-pixel shift of the input is not a shift of a stride-2 output); "anti-aliased" CNNs (Zhang, 2019) blur before subsampling to reduce this.

For physicists, periodic padding is the right choice when the grid *is* periodic: a spin configuration on a torus, a charge density in a unit cell, a turbulence snapshot with periodic boundary conditions. We use it in the worked examples.

---

## 13.2 Convolution mechanics: shapes, padding, stride, dilation

### The layer and its tensors

`nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')` expects input of shape $(N, C_\text{in}, H, W)$ (batch first, channels second — "NCHW") and holds

- `weight` of shape $(C_\text{out},\;C_\text{in}/\text{groups},\;k_H,\;k_W)$,
- `bias` of shape $(C_\text{out},)$ (or `None` with `bias=False`, the usual choice when a BatchNorm follows).

An unbatched input of shape $(C_\text{in},H,W)$ is also accepted and returns $(C_\text{out},H',W')$. The functional form `F.conv2d(input, weight, bias, stride, padding, dilation, groups)` takes the weight explicitly, which is handy for weight sharing tricks and hypernetworks. `Conv1d` and `Conv3d` are identical in spirit with one or three spatial dimensions.

### The output-size formula

Along each spatial axis with input length $n$, kernel $k$, padding $p$ (on *each* side), stride $s$ and dilation $d$:
$$
n_\text{out}=\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1 .
$$
Read it as: the *effective* kernel extent is $d(k-1)+1$; the padded length is $n+2p$; the number of valid placements with step $s$ is $\lfloor(\text{padded}-\text{extent})/s\rfloor+1$. Memorise three special cases:

| Setting | Output length | Use |
|---|---|---|
| $k=3,p=1,s=1$ | $n$ | "same" conv, the workhorse |
| $k=3,p=1,s=2$ | $\lceil n/2\rceil$ | downsample by 2 |
| $k=1,p=0,s=1$ | $n$ | 1×1 "pointwise" conv: mixes channels only |

### Padding

- `padding=int` or a tuple `(pH, pW)` pads both sides symmetrically.
- `padding='valid'` means no padding; `padding='same'` pads so that the output size equals the input size. `'same'` is only allowed with `stride=1`; for even kernels PyTorch pads asymmetrically (the extra pixel goes on the right/bottom).
- `padding_mode` is one of `'zeros'`, `'reflect'`, `'replicate'`, `'circular'`. For asymmetric or exotic padding, call `F.pad` yourself and use `padding=0`.

### Stride and dilation

Stride $s>1$ subsamples the output; it is the cheapest way to reduce resolution and is used instead of pooling in many modern networks. Dilation $d>1$ spreads the kernel taps $d$ pixels apart ("à trous" convolution), enlarging the receptive field without extra parameters or loss of resolution — the basis of WaveNet and DeepLab.

Let us implement the definition with explicit loops, compare it to `F.conv2d`, and check the output-size formula over a grid of settings.

```python
import itertools
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def conv2d_loops(x, w, b, stride=1, padding=0, dilation=1):
    """Direct implementation of the cross-correlation formula (NCHW)."""
    N, C, H, W = x.shape
    O, _, kH, kW = w.shape
    xp = F.pad(x, (padding, padding, padding, padding))
    Ho = (H + 2 * padding - dilation * (kH - 1) - 1) // stride + 1
    Wo = (W + 2 * padding - dilation * (kW - 1) - 1) // stride + 1
    y = torch.zeros(N, O, Ho, Wo)
    for i in range(Ho):
        for j in range(Wo):
            hs, ws = i * stride, j * stride
            patch = xp[:, :, hs:hs + dilation * (kH - 1) + 1:dilation,
                             ws:ws + dilation * (kW - 1) + 1:dilation]   # (N,C,kH,kW)
            y[:, :, i, j] = torch.einsum("nchw,ochw->no", patch, w) + b
    return y

x = torch.randn(2, 3, 9, 11)
w = torch.randn(4, 3, 3, 3)
b = torch.randn(4)
y_ref = F.conv2d(x, w, b, stride=2, padding=1, dilation=2)
y_me = conv2d_loops(x, w, b, stride=2, padding=1, dilation=2)
print("shapes:", tuple(y_ref.shape), tuple(y_me.shape))
print("max |diff|:", (y_ref - y_me).abs().max().item())

def out_len(n, k, p, s, d):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1

bad = 0
for n, k, p, s, d in itertools.product([7, 8, 15], [1, 2, 3, 5], [0, 1, 2], [1, 2, 3], [1, 2]):
    if n + 2 * p < d * (k - 1) + 1:
        continue                      # kernel larger than padded input
    got = F.conv1d(torch.zeros(1, 1, n), torch.zeros(1, 1, k), padding=p, stride=s, dilation=d).shape[-1]
    bad += got != out_len(n, k, p, s, d)
print("formula mismatches:", bad)
```

What you should see:

```text
shapes: (2, 4, 4, 5) (2, 4, 4, 5)
max |diff|: 1.9073486328125e-06
formula mismatches: 0
```

For $H=9$: $\lfloor(9+2-2\cdot2-1)/2\rfloor+1=\lfloor 6/2\rfloor+1=4$; for $W=11$: $\lfloor 8/2\rfloor+1=5$. The loop version agrees with PyTorch to float32 round-off, and the formula matches PyTorch in all 200-odd configurations.

Now the padding modes and the `'same'` restrictions:

```python
import torch
import torch.nn as nn

x = torch.arange(1., 6.).view(1, 1, 5)        # [1,2,3,4,5]
for mode in ["zeros", "reflect", "replicate", "circular"]:
    conv = nn.Conv1d(1, 1, 3, padding=2, padding_mode=mode, bias=False)
    # Look at the padded signal through an identity kernel centred on tap 1
    with torch.no_grad():
        conv.weight.zero_(); conv.weight[0, 0, 1] = 1.0
        # padding=2, kernel 3 -> output length 7 = padded signal without the outer ring
        print(f"{mode:9s}", conv(x).flatten().tolist())

same = nn.Conv2d(3, 8, kernel_size=4, padding="same")      # even kernel: asymmetric padding
print("same, even kernel:", tuple(same(torch.randn(1, 3, 10, 10)).shape))
try:
    nn.Conv2d(3, 8, 3, stride=2, padding="same")
except ValueError as e:
    print("ValueError:", e)
```

What you should see:

```text
zeros     [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0]
reflect   [2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0]
replicate [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0]
circular  [5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0]
same, even kernel: (1, 8, 10, 10)
ValueError: padding='same' is not supported for strided convolutions
```

`reflect` mirrors *without* repeating the edge sample (… 3, 2, | 1, 2, 3 …), `replicate` repeats the edge, `circular` wraps around. Reflect padding requires the padding to be smaller than the input length.

!!! warning "Pitfalls with shapes"
    * `nn.Conv2d` wants **channels first**. An image loaded as $(H,W,3)$ (NumPy, PIL, matplotlib convention) must be permuted: `x.permute(2, 0, 1)`. Passing $(N,H,W,C)$ with $C=3$ often raises `expected input to have 3 channels, but got 32 channels` — or, worse, runs silently if $W$ happens to equal `in_channels`.
    * With stride 2, odd and even sizes behave differently: $n=7\to4$, $n=8\to4$. Upsampling 4 back gives 8, not 7, so U-Net skip connections can mismatch by one pixel; use `output_padding`, `F.interpolate(size=...)`, or crop.
    * `padding='same'` with `dilation>1` is fine; with `stride>1` it is an error.

---

## 13.3 Under the hood: im2col, the backward pass and transposed convolution

### Convolution is a matrix multiply in disguise

`F.unfold` (`nn.Unfold`) extracts every sliding $k_H\times k_W$ patch of every channel into a column: an input of shape $(N,C,H,W)$ becomes $(N, C k_H k_W, L)$ with $L=H_\text{out}W_\text{out}$ columns. Convolution is then one batched matrix multiply with the weight reshaped to $(C_\text{out}, C k_H k_W)$:
$$
Y = W_\text{mat}\,\mathrm{unfold}(X)\quad\in\mathbb{R}^{C_\text{out}\times L}.
$$
This "im2col + GEMM" algorithm is how many CPU backends (and early GPU libraries) compute convolutions: it turns an awkward 6-deep loop into the most optimised routine in numerical computing. Its cost is memory — every input pixel is copied $k_Hk_W$ times. Production libraries (oneDNN on CPU, cuDNN on GPU) choose among direct, im2col, FFT and Winograd algorithms per layer shape; `torch.backends.cudnn.benchmark = True` asks cuDNN to time the candidates once and cache the fastest.

The FLOP count of a convolution follows from the GEMM picture: each output element needs $C_\text{in}k_Hk_W/\text{groups}$ multiply-adds, so
$$
\text{MACs}=N\,C_\text{out}\,H_\text{out}W_\text{out}\,\frac{C_\text{in}}{\text{groups}}\,k_Hk_W .
$$

### The backward pass is also a convolution

Let $y=\mathrm{conv}(x,w)$ and $g=\partial\mathcal L/\partial y$. Because convolution is linear in $x$ and in $w$:

* $\partial\mathcal L/\partial x = \mathrm{conv}^\top(g, w)$ — the *adjoint* of convolution, which is a **transposed convolution** of $g$ with the same kernel (`F.conv_transpose2d`);
* $\partial\mathcal L/\partial w_{o,c,u,v}=\sum_{n,i,j} g_{n,o,i,j}\,x_{n,c,si+du-p,sj+dv-p}$ — a cross-correlation of the input with the output gradient;
* $\partial\mathcal L/\partial b_o=\sum_{n,i,j}g_{n,o,i,j}$.

PyTorch exposes these as `torch.nn.grad.conv2d_input` and `torch.nn.grad.conv2d_weight`. Let us verify everything: unfold-conv, the two gradient formulas and the adjoint identity $\langle \mathrm{conv}(x), g\rangle=\langle x,\mathrm{conv}^\top(g)\rangle$.

```python
import torch
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
x = torch.randn(2, 3, 10, 10, requires_grad=True)
w = torch.randn(5, 3, 3, 3, requires_grad=True)
s, p = 2, 1

# 1) im2col convolution
cols = F.unfold(x, kernel_size=3, padding=p, stride=s)        # (N, C*k*k, L)
print("unfold shape:", tuple(cols.shape))
y_mm = (w.view(5, -1) @ cols).view(2, 5, 5, 5)                # (O, Ck^2) @ (N, Ck^2, L)
y = F.conv2d(x, w, stride=s, padding=p)
print("im2col vs conv2d:", (y - y_mm).abs().max().item())
print("memory blow-up of unfold:", cols.numel() / x.numel())

# 2) gradients
g = torch.randn_like(y)
y.backward(g)
gx = F.conv_transpose2d(g, w.detach(), stride=s, padding=p, output_padding=1)
gw = torch.nn.grad.conv2d_weight(x.detach(), w.shape, g, stride=s, padding=p)
print("dL/dx via conv_transpose2d:", (x.grad - gx).abs().max().item())
print("dL/dw via conv2d_weight   :", (w.grad - gw).abs().max().item())

# 3) adjoint identity <conv(x), g> = <x, conv^T(g)>
lhs = (y.detach() * g).sum()
rhs = (x.detach() * gx).sum()
print(f"<Ax,g> = {lhs.item():.4f},  <x,A^T g> = {rhs.item():.4f}")
```

What you should see:

```text
unfold shape: (2, 27, 25)
im2col vs conv2d: 2.86102294921875e-06
memory blow-up of unfold: 2.25
dL/dx via conv_transpose2d: 0.0
dL/dw via conv2d_weight   : 0.0
<Ax,g> = -36.0486,  <x,A^T g> = -36.0486
```

The two gradient checks give exactly zero difference because autograd's convolution backward calls the very same kernels. With stride 2 the blow-up is only $9/4=2.25$ because there are a quarter as many patches; at stride 1 it would be $\approx 9$. Note the `output_padding=1` in the gradient: a stride-2 conv maps both 9 and 10 pixels to 5, so the transposed conv must be told which size to produce (more below).

### Transposed convolution (a.k.a. "deconvolution")

`nn.ConvTranspose2d` computes the adjoint map: every *input* pixel scatters a copy of the kernel, scaled by its value, into the output, with the copies placed $s$ pixels apart and overlapping contributions summed. It is the standard learned upsampling layer (decoders, U-Nets, GAN generators). Its output size is
$$
n_\text{out}=(n-1)s-2p+d(k-1)+\text{output\_padding}+1,
$$
and its weight has shape $(C_\text{in},\,C_\text{out}/\text{groups},\,k_H,\,k_W)$ — **in and out are swapped** relative to `Conv2d`, because it is the transpose of a conv from `out` to `in` channels.

```python
import torch
import torch.nn as nn

up = nn.ConvTranspose2d(8, 4, kernel_size=4, stride=2, padding=1)
print("weight:", tuple(up.weight.shape))
for n in [5, 8, 16]:
    print(n, "->", up(torch.randn(1, 8, n, n)).shape[-1])

# output_padding resolves the ambiguity of stride-2 downsampling
down = nn.Conv2d(1, 1, 3, stride=2, padding=1)
up3 = nn.ConvTranspose2d(1, 1, 3, stride=2, padding=1)
for n in [9, 10]:
    z = down(torch.randn(1, 1, n, n))
    print(f"n={n}: down -> {z.shape[-1]}, up -> {up3(z).shape[-1]}, "
          f"up(output_size) -> {up3(z, output_size=[n, n]).shape[-1]}")

# Checkerboard: overlap count of a k=3, s=2 transposed conv applied to all-ones input
with torch.no_grad():
    ones = nn.ConvTranspose2d(1, 1, 3, stride=2, bias=False)
    ones.weight.fill_(1.0)
    print(ones(torch.ones(1, 1, 4, 4))[0, 0, :5, :5])
```

What you should see:

```text
weight: (8, 4, 4, 4)
5 -> 10
8 -> 16
16 -> 32
n=9: down -> 5, up -> 9, up(output_size) -> 9
n=10: down -> 5, up -> 9, up(output_size) -> 10
tensor([[1., 1., 2., 1., 2.],
        [1., 1., 2., 1., 2.],
        [2., 2., 4., 2., 4.],
        [1., 1., 2., 1., 2.],
        [2., 2., 4., 2., 4.]])
```

The $k=4,s=2,p=1$ combination exactly doubles the size, which is why it is the DCGAN default. The last tensor shows the **checkerboard artefact** (Odena et al., 2016): when the kernel size is not divisible by the stride, output pixels receive unequal numbers of contributions (1, 2 or 4 here), and a constant input produces a periodic pattern. Remedies: kernel divisible by stride ($k=4,s=2$), or "resize-convolution" — `F.interpolate(scale_factor=2, mode="nearest")` followed by a $3\times3$ conv.

!!! warning "Pitfalls"
    * `ConvTranspose2d` is not the inverse of `Conv2d`; it is the transpose. It restores the *shape*, not the values.
    * Forgetting `output_size`/`output_padding` gives off-by-one shapes in encoder–decoder networks with odd inputs.
    * `F.unfold` on large feature maps can exhaust memory (factor $k^2$ at stride 1); use it for teaching, small kernels or patch extraction, not as your production conv.

---

## 13.4 Groups, depthwise, separable and 1×1 convolutions

### Grouped convolution

With `groups=G`, the $C_\text{in}$ input channels and $C_\text{out}$ output channels are split into $G$ groups; group $g$'s outputs see only group $g$'s inputs. Both channel counts must be divisible by $G$. Parameters and FLOPs shrink by a factor $G$. AlexNet used $G=2$ to split across two GPUs; ResNeXt (Xie et al., 2017) made "cardinality" a design dimension.

### Depthwise and depthwise-separable convolution

The extreme `groups=C_in` (with $C_\text{out}=mC_\text{in}$, usually $m=1$) is a **depthwise** convolution: each channel is filtered by its own $k\times k$ kernel, with no channel mixing. Following it with a **pointwise** $1\times1$ convolution that mixes channels gives a **depthwise-separable** convolution (Xception, MobileNet). It factorises the spatial and the channel mixing:
$$
\underbrace{C_\text{in}C_\text{out}k^2}_{\text{standard}}\quad\text{vs}\quad \underbrace{C_\text{in}k^2}_{\text{depthwise}}+\underbrace{C_\text{in}C_\text{out}}_{\text{pointwise}},\qquad \text{ratio}=\frac1{C_\text{out}}+\frac1{k^2}.
$$
For $k=3$ and $C_\text{out}=256$ this is about $8.5\times$ fewer parameters and FLOPs. ConvNeXt (Liu et al., 2022) uses large $7\times7$ depthwise kernels, which are cheap precisely because they are depthwise.

### 1×1 convolutions

A $1\times1$ convolution is a `Linear` layer applied independently at every pixel: it mixes channels without looking at neighbours. Uses: reducing channels before an expensive $3\times3$ (bottleneck blocks, Inception), projecting the shortcut in a ResNet when shapes change, producing per-pixel class scores in segmentation heads.

```python
import torch
import torch.nn as nn

def n_params(m):
    return sum(p.numel() for p in m.parameters())

C_in, C_out, k = 64, 128, 3
std = nn.Conv2d(C_in, C_out, k, padding=1, bias=False)
grp = nn.Conv2d(C_in, C_out, k, padding=1, groups=4, bias=False)
sep = nn.Sequential(nn.Conv2d(C_in, C_in, k, padding=1, groups=C_in, bias=False),  # depthwise
                    nn.Conv2d(C_in, C_out, 1, bias=False))                          # pointwise
print("standard :", n_params(std), tuple(std.weight.shape))
print("groups=4 :", n_params(grp), tuple(grp.weight.shape))
print("separable:", n_params(sep), "ratio", round(n_params(std) / n_params(sep), 2))

# groups=G is the same as G independent convs on channel slices
torch.manual_seed(0)
x = torch.randn(2, C_in, 16, 16)
y = grp(x)
w_chunks = grp.weight.chunk(4, dim=0)            # 4 x (32, 16, 3, 3)
x_chunks = x.chunk(4, dim=1)                     # 4 x (2, 16, 16, 16)
y_split = torch.cat([nn.functional.conv2d(xc, wc, padding=1)
                     for xc, wc in zip(x_chunks, w_chunks)], dim=1)
print("grouped == split convs:", torch.allclose(y, y_split, atol=1e-5))

# 1x1 conv == Linear over the channel dimension at every pixel
pw = nn.Conv2d(C_in, C_out, 1)
lin = nn.Linear(C_in, C_out)
lin.weight.data = pw.weight.data.view(C_out, C_in).clone()
lin.bias.data = pw.bias.data.clone()
y1 = pw(x)
y2 = lin(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
print("1x1 conv == per-pixel Linear:", torch.allclose(y1, y2, atol=1e-5))

macs = lambda m, H, W: sum(l.weight.numel() * H * W for l in m.modules() if isinstance(l, nn.Conv2d))
print("MACs per image at 16x16: standard", macs(std, 16, 16), " separable", macs(sep, 16, 16))
```

What you should see:

```text
standard : 73728 (128, 64, 3, 3)
groups=4 : 18432 (128, 16, 3, 3)
separable: 8768 ratio 8.41
grouped == split convs: True
1x1 conv == per-pixel Linear: True
MACs per image at 16x16: standard 18874368  separable 2244608
```

The grouped weight has shape $(128, 64/4, 3, 3)=(128,16,3,3)$; its four chunks along dim 0 act on the four channel slices. The MAC count of a stride-1 "same" conv is just (weight elements) × (output pixels), which is why the helper above works.

!!! warning "Depthwise convs are cheap in FLOPs, not always in time"
    Depthwise convolutions have very low arithmetic intensity (few FLOPs per byte moved), so on GPUs they are often memory-bound and run far below peak; an 8× FLOP reduction may give only a 2–3× speed-up. Always benchmark ([Chapter 23](23-performance.md)) rather than trusting FLOP counts.

---
## 13.5 Pooling and downsampling

Pooling layers summarise a neighbourhood with a fixed, parameter-free function. They downsample (cheaper later layers, larger receptive fields) and add a little local translation invariance.

| Layer | Operation | Notes |
|---|---|---|
| `nn.MaxPool2d(k, stride=k, padding=0, dilation=1, return_indices=False, ceil_mode=False)` | max over window | `stride` defaults to `kernel_size`; gradient flows only to the argmax |
| `nn.AvgPool2d(k, stride=k, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)` | mean over window | gradient spread uniformly |
| `nn.AdaptiveAvgPool2d(out)` / `nn.AdaptiveMaxPool2d(out)` | pools to a *fixed output size* whatever the input size | `out=1` gives **global average pooling** |
| `nn.LPPool2d(p, k)` | $(\sum x^p)^{1/p}$ | interpolates between avg ($p=1$, up to scale) and max ($p\to\infty$) |
| `nn.MaxUnpool2d(k)` | places values back at stored argmax positions | used in SegNet-style decoders |

Three details trip people up:

* **`stride` defaults to `kernel_size` for pooling** (non-overlapping windows), but to 1 for convolution.
* **`ceil_mode=True`** replaces the floor in the output-size formula by a ceiling, so a partial window at the border still produces an output (windows that would start entirely in the right padding are dropped).
* **Adaptive pooling bins** for output index $i$ cover input indices $\lfloor i n/m\rfloor$ to $\lceil (i+1)n/m\rceil-1$ (input length $n$, output length $m$). When $m$ does not divide $n$, bins have unequal sizes and may overlap.

Global average pooling (GAP), introduced in Network-in-Network (Lin et al., 2013) and used by every ResNet, replaces large fully connected heads: the final feature map $(N,C,h,w)$ becomes $(N,C)$, making the network accept any input size and removing millions of parameters.

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
x = torch.arange(1., 26.).view(1, 1, 5, 5)
print("maxpool 2 (floor):\n", nn.MaxPool2d(2)(x)[0, 0])
print("maxpool 2 (ceil) :\n", nn.MaxPool2d(2, ceil_mode=True)(x)[0, 0])

# Gradient of max pooling reaches only the argmax entries
xg = x.clone().requires_grad_(True)
nn.MaxPool2d(2)(xg).sum().backward()
print("grad of maxpool:\n", xg.grad[0, 0])

# return_indices + MaxUnpool2d
pool = nn.MaxPool2d(2, return_indices=True)
unpool = nn.MaxUnpool2d(2)
y, idx = pool(x)
print("indices:", idx.flatten().tolist())
print("unpooled:\n", unpool(y, idx, output_size=x.shape)[0, 0])

# Adaptive pooling: any input size -> fixed output size
gap = nn.AdaptiveAvgPool2d(1)
for H in [7, 13, 32]:
    print(H, "->", tuple(gap(torch.randn(2, 64, H, H)).shape))
ap = nn.AdaptiveAvgPool1d(3)
print("adaptive bins on [0..6]:", ap(torch.arange(7.).view(1, 1, 7)).flatten().tolist())

# count_include_pad
avg_a = nn.AvgPool2d(3, stride=1, padding=1)
avg_b = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
ones = torch.ones(1, 1, 3, 3)
print("corner, count_include_pad=True :", round(avg_a(ones)[0, 0, 0, 0].item(), 4))
print("corner, count_include_pad=False:", avg_b(ones)[0, 0, 0, 0].item())
```

What you should see:

```text
maxpool 2 (floor):
 tensor([[ 7.,  9.],
        [17., 19.]])
maxpool 2 (ceil) :
 tensor([[ 7.,  9., 10.],
        [17., 19., 20.],
        [22., 24., 25.]])
grad of maxpool:
 tensor([[0., 0., 0., 0., 0.],
        [0., 1., 0., 1., 0.],
        [0., 0., 0., 0., 0.],
        [0., 1., 0., 1., 0.],
        [0., 0., 0., 0., 0.]])
indices: [6, 8, 16, 18]
unpooled:
 tensor([[ 0.,  0.,  0.,  0.,  0.],
        [ 0.,  7.,  0.,  9.,  0.],
        [ 0.,  0.,  0.,  0.,  0.],
        [ 0., 17.,  0., 19.,  0.],
        [ 0.,  0.,  0.,  0.,  0.]])
7 -> (2, 64, 1, 1)
13 -> (2, 64, 1, 1)
32 -> (2, 64, 1, 1)
adaptive bins on [0..6]: [1.0, 3.0, 5.0]
corner, count_include_pad=True : 0.4444
corner, count_include_pad=False: 1.0
```

The floor mode drops the last row and column of the $5\times5$ input; the ceil mode keeps them as partial windows. Indices are flattened positions within each $H\times W$ plane ($6=1\cdot5+1$ is the "7"). The adaptive 1D pooling of length 7 to 3 uses bins $[0,3)$, $[2,5)$, $[4,7)$ — overlapping because 3 does not divide 7 — whose means are 1, 3, 5. At the corner a $3\times3$ window over a padded all-ones image contains 4 real ones and 5 padded zeros, so the mean is $4/9$ with `count_include_pad=True` and $1$ otherwise.

!!! tip "Pooling or strided convolution?"
    Max pooling is a fixed non-linearity; a stride-2 convolution is a learned linear downsampler. Modern architectures (ResNet after the stem, ConvNeXt, most U-Nets) mostly use strided convolutions or "patchify" layers, keeping a single max-pool in the stem at most. For tasks where exact counts or intensities matter (physics fields, densities), average pooling or strided convs preserve more quantitative information than max pooling.

---

## 13.6 Receptive fields

The **receptive field** (RF) of a unit is the region of the input that can influence it. For a stack of layers with kernel sizes $k_l$, strides $s_l$ and dilations $d_l$, define the *jump* $j_l=\prod_{i\le l}s_i$ (distance in input pixels between adjacent units of layer $l$, $j_0=1$). Then
$$
r_l=r_{l-1}+d_l(k_l-1)\,j_{l-1},\qquad r_0=1 .
$$
So stride multiplies the growth of everything that follows: two stride-2 layers early on quadruple the RF growth of all later $3\times3$ convs. A stack of $L$ stride-1 $3\times3$ convs has $r=2L+1$, growing only linearly; dilation $d_l=2^l$ (WaveNet) grows it exponentially.

Two $3\times3$ convs have the same RF ($5\times5$) as one $5\times5$ conv but $2\cdot9C^2=18C^2$ instead of $25C^2$ parameters and an extra non-linearity — the central argument of VGG (Simonyan & Zisserman, 2014).

We can *measure* the RF with autograd: the gradient of one output unit with respect to the input is non-zero exactly inside its receptive field (as long as nothing cancels — we use positive weights and no ReLU dead zones to be safe).

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
def rf_formula(layers):
    r, j = 1, 1
    for k, s, d in layers:
        r += d * (k - 1) * j
        j *= s
    return r, j

def rf_measured(net, size=129):
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    y = net(x)
    c = (y.shape[-2] // 2, y.shape[-1] // 2)
    y[0, 0, c[0], c[1]].backward()
    nz = (x.grad[0, 0].abs() > 0).nonzero()
    return (nz[:, 0].max() - nz[:, 0].min() + 1).item()

def make(layers):
    mods = [nn.Conv2d(1, 1, k, stride=s, dilation=d, padding=d * (k - 1) // 2) for k, s, d in layers]
    net = nn.Sequential(*mods)
    for m in mods:
        nn.init.constant_(m.weight, 0.1)
    return net

configs = {
    "3 x conv3"              : [(3, 1, 1)] * 3,
    "conv5"                  : [(5, 1, 1)],
    "conv3 s2, conv3, conv3" : [(3, 2, 1), (3, 1, 1), (3, 1, 1)],
    "dilated 1,2,4,8"        : [(3, 1, 1), (3, 1, 2), (3, 1, 4), (3, 1, 8)],
    "ResNet stem: 7s2,pool3s2": [(7, 2, 1), (3, 2, 1)],
}
for name, layers in configs.items():
    r, j = rf_formula(layers)
    print(f"{name:26s} formula RF={r:3d} jump={j}  measured RF={rf_measured(make(layers))}")
```

What you should see:

```text
3 x conv3                  formula RF=  7 jump=1  measured RF=7
conv5                      formula RF=  5 jump=1  measured RF=5
conv3 s2, conv3, conv3     formula RF= 11 jump=2  measured RF=11
dilated 1,2,4,8            formula RF= 31 jump=1  measured RF=31
ResNet stem: 7s2,pool3s2   formula RF= 11 jump=4  measured RF=11
```

(We modelled the stem's max-pool as a conv with the same window, which has the same RF.) Dilations 1, 2, 4, 8 reach 31 pixels with four layers; four plain $3\times3$ layers would reach only 9.

### The *effective* receptive field

The theoretical RF is the region that *can* matter; Luo et al. (2016) showed that the gradient magnitude inside it is roughly Gaussian and concentrated near the centre, so the **effective receptive field** is much smaller, growing like $\sqrt{L}$ rather than $L$ (a central-limit argument: the gradient is a sum over random paths). Training enlarges it, and residual connections and large kernels change its shape. You can see it by repeating the measurement with random weights and plotting $|\partial y/\partial x|$; we do this in Exercise 13.6.

!!! warning "Receptive field vs input size"
    If the receptive field of your last layer is smaller than the objects you need to recognise, no amount of training will fix it. Conversely, a network whose RF is much larger than the image relies heavily on zero padding. For a physics grid (e.g. correlations of length $\xi$ in a spin system), make sure the RF of the final layer exceeds a few $\xi$ before global pooling.

---

## 13.7 A complete CNN classifier on CPU

We now train a real CNN end to end. To stay self-contained we generate a **synthetic shapes dataset**: noisy $32\times32$ grey images containing one of four shapes (disc, square, cross, ring) at a random position and size. It is easy for a CNN and very hard for a linear model, because the class depends on spatial *arrangement*, not on pixel intensities at fixed positions.

The canonical CNN layout is a stack of stages, each `conv → norm → non-linearity` repeated, with the resolution halved and the channels doubled between stages, then global pooling and a linear classifier.

```python
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
def make_shapes(n, size=32, seed=0, noise=0.3):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    y = torch.randint(0, 4, (n,), generator=g)
    cx = torch.randint(9, size - 9, (n, 1, 1), generator=g)
    cy = torch.randint(9, size - 9, (n, 1, 1), generator=g)
    r = torch.randint(4, 9, (n, 1, 1), generator=g)
    dx, dy = xx - cx, yy - cy
    d2 = dx ** 2 + dy ** 2
    disc = d2 <= r ** 2
    square = (dx.abs() <= r) & (dy.abs() <= r)
    cross = ((dx.abs() <= r) & (dy.abs() <= 1)) | ((dy.abs() <= r) & (dx.abs() <= 1))
    ring = (d2 <= r ** 2) & (d2 >= (r - 2) ** 2)
    masks = torch.stack([disc, square, cross, ring], 1)
    img = masks[torch.arange(n), y].float() + noise * torch.randn(n, size, size, generator=g)
    return img.unsqueeze(1), y

torch.manual_seed(0)
Xtr, ytr = make_shapes(2000, seed=1)
Xte, yte = make_shapes(500, seed=2)

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class SmallCNN(nn.Module):
    def __init__(self, n_classes=4, w=16):
        super().__init__()
        self.features = nn.Sequential(
            block(1, w), block(w, w), nn.MaxPool2d(2),           # 32 -> 16
            block(w, 2 * w), block(2 * w, 2 * w), nn.MaxPool2d(2),  # 16 -> 8
            block(2 * w, 4 * w), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()

model = SmallCNN(w=8)
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
epochs, steps_per_epoch = 4, len(Xtr) // 64
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * steps_per_epoch)
t0 = time.time()
for epoch in range(epochs):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(steps_per_epoch):
        idx = perm[i * 64:(i + 1) * 64]
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    print(f"epoch {epoch}: last loss {loss.item():.3f}  test acc {accuracy(model, Xte, yte):.3f}")
print(f"training time: {time.time() - t0:.1f} s")

# A linear model on raw pixels for comparison
lin = nn.Linear(32 * 32, 4)
opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
for step in range(300):
    idx = torch.randint(0, len(Xtr), (128,))
    loss = F.cross_entropy(lin(Xtr[idx].flatten(1)), ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    print("linear model test acc:", round((lin(Xte.flatten(1)).argmax(1) == yte).float().mean().item(), 3))
```

What you should see (timings vary; the numbers below are from our run):

```text
parameters: 9004
epoch 0: last loss 0.923  test acc 0.560
epoch 1: last loss 0.556  test acc 0.674
epoch 2: last loss 0.316  test acc 0.928
epoch 3: last loss 0.284  test acc 0.958
training time: 26.7 s
linear model test acc: 0.388
```

A 9,004-parameter CNN reaches about 96% test accuracy in 124 optimizer steps, while a linear classifier on the raw pixels stays near 39% (chance is 25%). The CNN's per-epoch accuracy climbs unevenly early on: with a high learning rate the weights move quickly, and BatchNorm's running statistics (an exponential moving average over recent batches) lag behind, so eval-mode predictions can be worse than training-mode ones until the learning rate decays. The OneCycle schedule, which warms the learning rate up and then anneals it towards zero, is what makes the final epochs stable; with a constant learning rate you would see the test accuracy jump around from epoch to epoch. Everything here costs about 30 s on one CPU core (`torch.set_num_threads(1)` at the top of the block keeps small models fast when other programs share the machine; remove it on your own computer if you like).

!!! warning "Classic CNN training bugs"
    * Forgetting `model.eval()` at test time: BatchNorm then uses the *batch* statistics of the test batch (and updates its running averages with test data); Dropout stays active. Accuracy fluctuates with batch size.
    * `nn.ReLU(inplace=True)` right after an operation whose output autograd needs for its backward raises `RuntimeError: ... modified by an inplace operation`. After a BatchNorm it is safe (BN's backward saves its input, not its output).
    * `bias=True` in a conv followed by BatchNorm wastes parameters: BN subtracts the per-channel mean, cancelling the bias exactly.
    * Normalise inputs (per-channel mean/std of the training set). Unnormalised 0–255 pixel values slow training dramatically.

### Memory format: channels-last

A tensor of shape $(N,C,H,W)$ is stored by default with $W$ varying fastest (`torch.contiguous_format`). Many optimised convolution kernels (oneDNN on CPU, tensor cores on GPU) prefer **channels-last** storage, where $C$ varies fastest; the logical shape is unchanged, only the strides change ([Chapter 3](03-tensors-advanced.md)). Convert both the model and the inputs:

```python
import torch
import torch.nn as nn

x = torch.randn(8, 3, 32, 32)
xc = x.to(memory_format=torch.channels_last)
print("shape  :", tuple(xc.shape))
print("strides:", x.stride(), "->", xc.stride())
conv = nn.Conv2d(3, 16, 3, padding=1).to(memory_format=torch.channels_last)
y = conv(xc)
print("output is channels_last:", y.is_contiguous(memory_format=torch.channels_last))
print("same values:", torch.allclose(y, conv(x), atol=1e-5))
```

What you should see:

```text
shape  : (8, 3, 32, 32)
strides: (3072, 1024, 32, 1) -> (3072, 1, 96, 3)
output is channels_last: True
same values: True
```

Channels-last propagates through convs, BN and pointwise ops. On GPUs with mixed precision ([Chapter 23](23-performance.md)) it typically gives 10–30% speed-ups for CNNs; on CPU the gain depends on the backend, so measure.

---

## 13.8 Residual networks from scratch

### Why residual connections?

Before 2015, stacking more plain conv layers beyond about 20 made networks *worse* even on the training set — not overfitting but an optimisation failure (the "degradation problem"). He et al. (2016) reparametrised each block to learn a correction to the identity:
$$
x_{l+1}=\sigma\big(x_l+\mathcal F(x_l;W_l)\big)\quad(\text{post-activation}),\qquad
x_{l+1}=x_l+\mathcal F(x_l;W_l)\quad(\text{pre-activation, He et al. 2016b}).
$$
With pre-activation, unrolling gives $x_L=x_l+\sum_{i=l}^{L-1}\mathcal F(x_i)$, and the gradient
$$
\frac{\partial\mathcal L}{\partial x_l}=\frac{\partial\mathcal L}{\partial x_L}\Big(1+\frac{\partial}{\partial x_l}\sum_{i=l}^{L-1}\mathcal F(x_i)\Big)
$$
contains a direct term that does not pass through any weight matrix — gradients cannot vanish multiplicatively. A residual network also behaves like an ensemble of many shallower paths (Veit et al., 2016), and if the best thing a block can do is nothing, it only needs $\mathcal F\to0$, which is easy (weight decay pushes there anyway).

### The blocks

* **BasicBlock** (ResNet-18/34): two $3\times3$ convs, each followed by BN, ReLU after the first and after the addition.
* **Bottleneck** (ResNet-50/101/152): $1\times1$ reduce → $3\times3$ → $1\times1$ expand by 4, so the expensive $3\times3$ works on a quarter of the channels.
* When the block changes resolution (stride 2) or width, the shortcut is a **projection**: $1\times1$ conv with stride 2 + BN ("option B").
* **Stem**: $7\times7$ conv stride 2 → BN → ReLU → $3\times3$ max-pool stride 2, reducing $224\to56$. **Head**: global average pool → linear.

We build ResNet-18 and ResNet-50 with the same layer names and ordering as the reference implementation in torchvision, so that a reference `state_dict` would load into ours, and check the parameter counts: 11,689,512 and 25,557,032.

```python
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                            nn.BatchNorm2d(cout))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, width, stride=1):
        super().__init__()
        cout = width * self.expansion
        self.conv1 = nn.Conv2d(cin, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride, 1, bias=False)   # stride on the 3x3 ("ResNet v1.5")
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, cout, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                            nn.BatchNorm2d(cout))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, zero_init_residual=False):
        super().__init__()
        self.cin = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(block, 64, layers[0], 1)
        self.layer2 = self._make_layer(block, 128, layers[1], 2)
        self.layer3 = self._make_layer(block, 256, layers[2], 2)
        self.layer4 = self._make_layer(block, 512, layers[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        if zero_init_residual:          # each block starts as the identity
            for m in self.modules():
                last_bn = getattr(m, "bn3", None) if isinstance(m, Bottleneck) else getattr(m, "bn2", None)
                if isinstance(m, (BasicBlock, Bottleneck)):
                    nn.init.zeros_(last_bn.weight)

    def _make_layer(self, block, width, n, stride):
        blocks = [block(self.cin, width, stride)]
        self.cin = width * block.expansion
        blocks += [block(self.cin, width) for _ in range(n - 1)]
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))

count = lambda m: sum(p.numel() for p in m.parameters())
torch.manual_seed(0)
r18 = ResNet(BasicBlock, [2, 2, 2, 2])
r50 = ResNet(Bottleneck, [3, 4, 6, 3])
print(f"ResNet-18 parameters: {count(r18):,}")
print(f"ResNet-50 parameters: {count(r50):,}")
print("buffers in r18 (BN running stats + counters):", sum(b.numel() for b in r18.buffers()))
r18.eval()
with torch.no_grad():
    shapes = []
    x = torch.randn(1, 3, 224, 224)
    x = r18.maxpool(r18.relu(r18.bn1(r18.conv1(x)))); shapes.append(tuple(x.shape))
    for layer in [r18.layer1, r18.layer2, r18.layer3, r18.layer4]:
        x = layer(x); shapes.append(tuple(x.shape))
print(shapes)
print("first keys:", list(r18.state_dict())[:6])
z = ResNet(BasicBlock, [2, 2, 2, 2], zero_init_residual=True).eval()
xx = torch.randn(1, 64, 56, 56).relu()
print("zero-init block is identity on ReLU inputs:", torch.allclose(z.layer1[0](xx), xx))
```

What you should see:

```text
ResNet-18 parameters: 11,689,512
ResNet-50 parameters: 25,557,032
buffers in r18 (BN running stats + counters): 9620
[(1, 64, 56, 56), (1, 64, 56, 56), (1, 128, 28, 28), (1, 256, 14, 14), (1, 512, 7, 7)]
first keys: ['conv1.weight', 'bn1.weight', 'bn1.bias', 'bn1.running_mean', 'bn1.running_var', 'bn1.num_batches_tracked']
zero-init block is identity on ReLU inputs: True
```

Our counts match the reference models exactly, which is a strong check that every layer, shortcut and bias choice is right. The feature maps shrink $224\to56\to28\to14\to7$ while the channels grow $64\to512$; the final $7\times7$ map is averaged to 512 numbers. With `zero_init_residual=True` the last BN of each block has $\gamma=0$, so the residual branch outputs zero and the block computes $\mathrm{ReLU}(x)=x$ for non-negative $x$ — the network starts as a shallower one, which improves training of very deep ResNets (Goyal et al., 2017).

!!! note "Loading reference weights"
    Because the module names match, `r18.load_state_dict(torchvision_resnet18.state_dict())` would work. Matching names and shapes is the whole trick when re-implementing published architectures ([Chapter 31](31-research-engineering.md)).

### CIFAR-style ResNets

For $32\times32$ inputs the ImageNet stem destroys too much resolution ($32\to8$ immediately). CIFAR ResNets (ResNet-20/32/56 in the original paper) use a $3\times3$ stride-1 stem, three stages of widths 16, 32, 64 with $n$ BasicBlocks each ($6n+2$ layers), and no max-pool. We train one in the worked examples (Section 13.12) and in the exercises.

---
## 13.9 Modern convolutional building blocks, and convolutions in 1D and 3D

### Squeeze-and-excitation (channel attention)

An SE block (Hu et al., 2018) recalibrates channels: global-average-pool the feature map to a vector $z\in\mathbb R^C$, pass it through a tiny bottleneck MLP with a sigmoid to get gates $s=\sigma(W_2\,\mathrm{ReLU}(W_1z))\in(0,1)^C$, and multiply each channel by its gate. It costs almost nothing and lets the network use *global* context to decide which local features matter — a precursor of the attention mechanisms of [Chapter 15](15-attention-transformers.md).

### The ConvNeXt block

ConvNeXt (Liu et al., 2022) "modernised" ResNet using design choices borrowed from transformers: a $7\times7$ **depthwise** conv (large receptive field, cheap), **LayerNorm** over channels instead of BatchNorm, an **inverted bottleneck** MLP ($C\to4C\to C$ with GELU, implemented as $1\times1$ convs or as `Linear` layers in channels-last layout), a learnable per-channel **layer scale** initialised small ($10^{-6}$), and stochastic depth. It matches vision transformers of similar cost on ImageNet, which shows that much of the transformer advantage came from training recipes and macro-design, not attention itself.

### Dilated and atrous pyramids, and 1D/3D convolutions

* `nn.Conv1d` acts on $(N,C,L)$: audio, time series, spectra (X-ray diffraction patterns, Raman spectra), DNA sequences. **Causal** 1D convs (pad only on the left) with exponentially growing dilations are the WaveNet/TCN family — a strong alternative to RNNs ([Chapter 14](14-rnns.md)).
* `nn.Conv3d` acts on $(N,C,D,H,W)$: video, medical volumes, electron densities on a real-space grid, 3D turbulence. Cost grows with $k^3$, so $3\times3\times3$ kernels and early downsampling are the norm.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, c // r), nn.Linear(c // r, c)
    def forward(self, x):
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3))))))
        return x * s[:, :, None, None]

class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel dimension of an NCHW tensor."""
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtBlock(nn.Module):
    def __init__(self, c, layer_scale=1e-6):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = LayerNorm2d(c, eps=1e-6)
        self.pw1, self.pw2 = nn.Conv2d(c, 4 * c, 1), nn.Conv2d(4 * c, c, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(c, 1, 1))
    def forward(self, x):
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))

class CausalConv1d(nn.Conv1d):
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__(cin, cout, k, dilation=dilation)
        self.left = dilation * (k - 1)
    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))     # pad on the left only

torch.manual_seed(0)
x = torch.randn(2, 32, 16, 16)
print("SE out:", tuple(SE(32)(x).shape), "params", sum(p.numel() for p in SE(32).parameters()))
blk = ConvNeXtBlock(32)
print("ConvNeXt block params:", sum(p.numel() for p in blk.parameters()),
      "| starts near identity:", (blk(x) - x).abs().max().item() < 1e-4)

# Causality check: output at time t must not depend on inputs after t
tcn = nn.Sequential(CausalConv1d(1, 8, 3, 1), nn.ReLU(), CausalConv1d(8, 8, 3, 2), nn.ReLU(),
                    CausalConv1d(8, 1, 3, 4))
s = torch.randn(1, 1, 40, requires_grad=True)
tcn(s)[0, 0, 20].backward()
dep = (s.grad[0, 0].abs() > 0).nonzero().flatten()
print("output t=20 depends on inputs", dep.min().item(), "...", dep.max().item())

vol = torch.randn(1, 1, 24, 24, 24)
c3 = nn.Conv3d(1, 8, 3, stride=2, padding=1)
print("Conv3d:", tuple(c3(vol).shape), "weight", tuple(c3.weight.shape))
```

What you should see:

```text
SE out: (2, 32, 16, 16) params 552
ConvNeXt block params: 10048 | starts near identity: True
output t=20 depends on inputs 6 ... 20
Conv3d: (1, 8, 12, 12, 12) weight (8, 1, 3, 3, 3)
```

The causal TCN's output at $t=20$ depends on inputs 6 to 20: its receptive field is $1+2(1+2+4)=15$ samples, all in the past or present. Training such a model with a next-step loss never leaks the future.

---

## 13.10 Transfer learning

Training a large CNN from scratch needs millions of labelled images. **Transfer learning** reuses a network pretrained on a large source task (ImageNet classification, or self-supervised pretraining, [Chapter 21](21-self-supervised-finetuning.md)) as a feature extractor for a small target task. Early layers learn generic features (edges, colours, textures — Yosinski et al., 2014 showed they transfer almost perfectly); later layers are increasingly task-specific.

The standard recipes, in increasing order of cost and flexibility:

1. **Feature extraction / linear probe**: freeze the whole backbone (`requires_grad_(False)`, put it in `eval()` mode), replace the head, train only the head. Fast, robust with very little data.
2. **Fine-tune the top**: unfreeze the last stage(s) as well.
3. **Full fine-tuning**: train everything, with a smaller learning rate on the backbone than on the new head (**discriminative learning rates** via parameter groups, [Chapter 8](08-losses-optimizers.md)), often after a few epochs of head-only training so that the random head does not send large destructive gradients into the pretrained features.

With torchvision installed, the canonical code looks like this (not runnable here because torchvision is not part of this course's environment and the weights are downloaded):

```python
# no-check  (needs torchvision and a weight download)
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=weights)
preprocess = weights.transforms()          # resize 256, centre-crop 224, ImageNet mean/std

# 1) Feature extraction: freeze everything, replace the head
for p in model.parameters():
    p.requires_grad_(False)
model.fc = nn.Linear(model.fc.in_features, 10)       # new head is trainable by default

# 2) Full fine-tuning with discriminative learning rates
for p in model.parameters():
    p.requires_grad_(True)
head = list(model.fc.parameters())
backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
opt = torch.optim.AdamW([{"params": backbone, "lr": 1e-4},
                         {"params": head, "lr": 1e-3}], weight_decay=0.05)
```

### BatchNorm during transfer

BatchNorm is the part people get wrong. A pretrained BN layer holds running statistics of the *source* data. Options:

* **Frozen backbone**: keep BN layers in `eval()` mode so they use the stored statistics. Calling `model.train()` on the whole model would silently switch them back to batch statistics and *update the running averages* — even though no parameter has `requires_grad=True`. Running statistics are buffers, updated in the forward pass, not by the optimizer.
* **Fine-tuning with small batches**: batch statistics from 4–8 images are noisy; keep BN in eval mode (frozen statistics, trainable or frozen affine parameters), or replace BN by GroupNorm.
* **Domain shift** (e.g. natural images → micrographs): re-estimating BN statistics on target data alone (AdaBN, Li et al., 2016) is a cheap and surprisingly strong adaptation.

### A runnable CPU version

To make the whole workflow runnable here, we pretrain our own small CNN on a *source* task (the four synthetic shapes of Section 13.7, on $24\times24$ images to keep the run short) and transfer it to a *target* task with little data: noisier images (noise 0.6 instead of 0.3) labelled only as **rounded** (disc, ring) versus **angular** (square, cross), with just 40 labelled training images. We compare training from scratch, a linear probe and full fine-tuning with discriminative learning rates.

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
S = 24
yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def shapes(kind, cx, cy, r):
    """Vectorised: kind, cx, cy, r are (n,1,1) tensors -> (n,S,S) float masks."""
    dx, dy = xx - cx, yy - cy
    d2 = dx ** 2 + dy ** 2
    m = torch.stack([d2 <= r * r, (dx.abs() <= r) & (dy.abs() <= r),
                     ((dx.abs() <= r) & (dy.abs() <= 1)) | ((dy.abs() <= r) & (dx.abs() <= 1)),
                     (d2 <= r * r) & (d2 >= (r - 2) ** 2)], 1)
    return m[torch.arange(len(kind)), kind.flatten()].float()

def draw(n, g, noise):
    k = torch.randint(0, 4, (n, 1, 1), generator=g)
    c = torch.randint(8, S - 8, (2, n, 1, 1), generator=g)
    X = shapes(k, c[0], c[1], torch.randint(4, 8, (n, 1, 1), generator=g))
    return (X + noise * torch.randn(X.shape, generator=g)).unsqueeze(1), k.flatten()

def source_data(n, g):                       # label = which of the 4 shapes
    return draw(n, g, noise=0.3)

def target_data(n, g):                       # noisier images, label = rounded (disc/ring) vs angular
    X, k = draw(n, g, noise=0.6)
    return X, ((k == 1) | (k == 2)).long()    # 1 = square or cross

def backbone():
    def b(ci, co):
        return [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU()]
    return nn.Sequential(*b(1, 8), nn.MaxPool2d(2), *b(8, 16), nn.MaxPool2d(2), *b(16, 32),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())

def train(model, X, y, groups, steps, bs=32, freeze_bn=False):
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    for _ in range(steps):
        model.train()
        if freeze_bn:                        # keep pretrained BN statistics
            model[0].eval()
        idx = torch.randint(0, len(X), (bs,))
        loss = F.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()

def acc(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()

g = torch.Generator().manual_seed(1)
Xs, ys = source_data(2000, g)
Xt, yt = target_data(40, g)
Xv, yv = target_data(600, g)

# --- pretraining on the source task
src = nn.Sequential(backbone(), nn.Linear(32, 4))
train(src, Xs, ys, [{"params": src.parameters(), "lr": 3e-3}], steps=400, bs=64)
print("source accuracy (train):", round(acc(src, Xs, ys), 3))

results = {}
# (a) from scratch
torch.manual_seed(0)
m = nn.Sequential(backbone(), nn.Linear(32, 2))
train(m, Xt, yt, [{"params": m.parameters(), "lr": 3e-3}], steps=150)
results["scratch"] = acc(m, Xv, yv)
# (b) linear probe: frozen backbone in eval mode, new head
m = nn.Sequential(copy.deepcopy(src[0]), nn.Linear(32, 2))
m[0].requires_grad_(False)
train(m, Xt, yt, [{"params": m[1].parameters(), "lr": 1e-2}], steps=150, freeze_bn=True)
results["linear probe"] = acc(m, Xv, yv)
# (c) full fine-tuning, smaller LR on the backbone
m = nn.Sequential(copy.deepcopy(src[0]), nn.Linear(32, 2))
train(m, Xt, yt, [{"params": m[0].parameters(), "lr": 3e-4},
                  {"params": m[1].parameters(), "lr": 3e-3}], steps=150)
results["fine-tune"] = acc(m, Xv, yv)
for k, v in results.items():
    print(f"{k:13s} target accuracy: {v:.3f}")
```

What you should see:

```text
source accuracy (train): 0.891
scratch       target accuracy: 0.592
linear probe  target accuracy: 0.710
fine-tune     target accuracy: 0.720
```

With only 40 noisy labelled images, the network trained from scratch barely beats chance (0.59 for a balanced binary task). Reusing the pretrained backbone lifts accuracy to about 0.71 even when only the 66-parameter head is trained, because the source task already taught the backbone to tell discs and rings from squares and crosses; fine-tuning everything with a 10× smaller backbone learning rate is slightly better still. On real data the gap is usually larger, and with more target data full fine-tuning pulls further ahead of the linear probe. Note the `freeze_bn=True` path: the probe re-applies `eval()` to the backbone after every `model.train()` call.

!!! warning "Transfer-learning pitfalls"
    * **Preprocessing mismatch**: a pretrained model expects exactly the normalisation and resolution it was trained with (for torchvision ImageNet models: RGB in $[0,1]$, then mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`). Grey-scale scientific images need replicating to 3 channels or averaging the first conv's weights over the input channels.
    * **Frozen ≠ eval**: `requires_grad_(False)` stops gradient updates; it does *not* stop BN running statistics from updating. You need `.eval()` on those modules too, re-applied after every `model.train()` call.
    * **Optimizer and frozen parameters**: pass only trainable parameters to the optimizer, or make sure frozen ones have `grad=None`; with weight decay, AdamW would otherwise still shrink parameters whose gradient is zero (not `None`).
    * **Learning rate too high** for the backbone destroys pretrained features in the first few hundred steps ("catastrophic forgetting"). Use warm-up and a 3–10× smaller backbone LR.

---

## 13.11 Looking inside: feature maps, saliency and Grad-CAM

Forward hooks ([Chapter 7](07-nn-module.md)) let us capture intermediate activations without changing the model. Three classic inspection tools:

* **Feature maps and filters**: the first-layer kernels of an image CNN look like oriented edge and colour detectors (Gabor-like); deeper maps respond to increasingly abstract patterns.
* **Saliency maps** (Simonyan et al., 2013): $|\partial y_c/\partial x|$, the gradient of the class score with respect to the input pixels. Cheap but noisy; SmoothGrad averages it over noisy copies of the input; Integrated Gradients (Sundararajan et al., 2017) integrates it along a path from a baseline and satisfies an axiom of completeness.
* **Grad-CAM** (Selvaraju et al., 2017): take the last conv feature maps $A^k$ ($k$ = channel), weight each by the spatially averaged gradient $\alpha_k=\frac1{hw}\sum_{ij}\partial y_c/\partial A^k_{ij}$, and form $\mathrm{ReLU}(\sum_k\alpha_kA^k)$: a coarse heat map of where the evidence for class $c$ lies.

We train a small CNN to detect a bright cross placed at a random position in noise, then check that Grad-CAM peaks at the cross.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
S = 24
yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def data(n):
    y = torch.randint(0, 2, (n,))
    pos = torch.randint(5, S - 5, (n, 2))
    X = 0.5 * torch.randn(n, 1, S, S)
    for i in range(n):
        if y[i]:
            cx, cy = pos[i]
            X[i, 0] += 1.5 * ((((xx - cx).abs() <= 3) & ((yy - cy).abs() <= 0)) |
                              (((yy - cy).abs() <= 3) & ((xx - cx).abs() <= 0))).float()
    return X, y, pos

X, y, _ = data(2000)
net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),       # <- Grad-CAM layer (index 5)
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 2))
opt = torch.optim.Adam(net.parameters(), 3e-3)
for step in range(250):
    idx = torch.randint(0, 2000, (32,))
    loss = F.cross_entropy(net(X[idx]), y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
Xt, yt, post = data(400)
with torch.no_grad():
    print("test accuracy:", (net(Xt).argmax(1) == yt).float().mean().item())

# Grad-CAM with a forward hook that also registers a tensor hook for the gradient
store = {}
def hook(module, inp, out):
    store["A"] = out
    out.register_hook(lambda g: store.__setitem__("dA", g))
h = net[5].register_forward_hook(hook)

hits, total = 0, 0
for i in torch.nonzero(yt).flatten()[:50]:
    x = Xt[i:i + 1].clone().requires_grad_(True)
    score = net(x)[0, 1]
    net.zero_grad(); score.backward()
    alpha = store["dA"].mean((2, 3), keepdim=True)           # (1, C, 1, 1)
    cam = F.relu((alpha * store["A"]).sum(1))[0]             # (12, 12)
    cam = F.interpolate(cam[None, None], size=(S, S), mode="bilinear")[0, 0]
    peak = torch.tensor(divmod(cam.argmax().item(), S))      # (row, col)
    true = post[i].flip(0)                                    # (cy, cx) -> (row, col)
    hits += int((peak - true).abs().max() <= 4); total += 1
    if total == 1:
        sal = x.grad[0, 0].abs()
        print("saliency peak (row, col):", divmod(sal.argmax().item(), S), " cross centre:", tuple(true.tolist()))
h.remove()
print(f"Grad-CAM peak within 4 px of the cross: {hits}/{total}")
```

What you should see:

```text
test accuracy: 0.987500011920929
saliency peak (row, col): (7, 10)  cross centre: (7, 10)
Grad-CAM peak within 4 px of the cross: 50/50
```

The detector is almost perfect (98.75% on 400 test images). For the first positive test image the single most salient pixel is exactly the centre of the planted cross, and for all 50 positive images we examined the Grad-CAM maximum lies within 4 pixels of the cross. The Grad-CAM map is computed at the $12\times12$ resolution of the chosen layer and upsampled, so 4 pixels is about its resolution limit.

!!! warning "Interpretation pitfalls"
    * A forward hook that stores `out` keeps the whole graph alive; store `out.detach()` if you only need values, and always `remove()` hooks you no longer need.
    * Saliency methods can look convincing even for randomly initialised networks ("Sanity checks for saliency maps", Adebayo et al., 2018). Validate explanations against known ground truth, as we did here with the planted cross.
    * Grad-CAM is coarse: its resolution is that of the chosen layer. Pick the last layer that still has spatial resolution.

---
## 13.12 Worked examples

### Worked example 13.12.1 — Finding the Ising critical temperature with a CNN

The 2D ferromagnetic Ising model on an $L\times L$ periodic lattice, $E=-J\sum_{\langle ij\rangle}s_is_j$ with $s_i=\pm1$, has an exact phase transition at $T_c=2/\ln(1+\sqrt2)\approx2.269\,J/k_B$ (Onsager). Carrasquilla and Melko (2017) showed that a neural network trained only on configurations far from $T_c$ — clearly ordered at low $T$, clearly disordered at high $T$ — locates the transition when evaluated in between. We reproduce this with a CNN using **circular padding** (the lattice is a torus) and global average pooling (so the classifier is translation invariant, like the physics).

Sampling uses the checkerboard Metropolis algorithm, vectorised over many lattices at once: the two sublattices of a checkerboard do not interact with themselves, so all spins of one colour can be updated in parallel. `torch.roll` computes the four neighbours with periodic boundaries.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
L, n_per_T, sweeps = 16, 40, 250
Ts = torch.linspace(1.2, 3.4, 23)

def sample_ising(Ts, n, L, sweeps):
    T = Ts.repeat_interleave(n).view(-1, 1, 1)            # (B,1,1) temperature of each lattice
    s = torch.ones(len(T), L, L)                            # cold start
    ii, jj = torch.meshgrid(torch.arange(L), torch.arange(L), indexing="ij")
    colours = [((ii + jj) % 2 == c) for c in (0, 1)]
    for _ in range(sweeps):
        for mask in colours:
            nb = (s.roll(1, 1) + s.roll(-1, 1) + s.roll(1, 2) + s.roll(-1, 2))
            dE = 2 * s * nb                                   # energy change if s flips (J=1)
            accept = torch.rand_like(s) < torch.exp(-dE / T)
            s = torch.where(mask & accept, -s, s)
    flip = torch.where(torch.rand(len(T), 1, 1) < 0.5, -1.0, 1.0)   # Z2 symmetry
    return (s * flip).unsqueeze(1), T.flatten()

X, T = sample_ising(Ts, n_per_T, L, sweeps)
m = X.mean((1, 2, 3)).abs()
print("|m| at T=1.2, 2.3, 3.4:", [round(m[T.isclose(torch.tensor(t))].mean().item(), 3) for t in (1.2, 2.3, 3.4)])

train = (T < 1.9) | (T > 2.7)
Xtr, ytr = X[train], (T[train] < 2.269).float()           # 1 = ordered
net = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1, padding_mode="circular"), nn.ReLU(),
    nn.Conv2d(16, 16, 3, padding=1, padding_mode="circular"), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1))
opt = torch.optim.Adam(net.parameters(), 3e-3)
for step in range(300):
    idx = torch.randint(0, len(Xtr), (64,))
    loss = F.binary_cross_entropy_with_logits(net(Xtr[idx]).squeeze(1), ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
print("final training loss:", round(loss.item(), 4))

with torch.no_grad():
    p = torch.sigmoid(net(X).squeeze(1))
p_T = torch.stack([p[T.isclose(t)].mean() for t in Ts])
for t, q in zip(Ts[::2], p_T[::2]):
    print(f"T={t:.1f}  P(ordered)={q:.2f}")
k = (p_T < 0.5).nonzero()[0].item()                        # first T with P < 0.5
Tc_est = Ts[k - 1] + (0.5 - p_T[k - 1]) * (Ts[k] - Ts[k - 1]) / (p_T[k] - p_T[k - 1])
print(f"estimated Tc = {Tc_est:.3f}  (Onsager: {2 / math.log(1 + math.sqrt(2)):.3f})")
```

What you should see:

```text
|m| at T=1.2, 2.3, 3.4: [0.997, 0.666, 0.153]
final training loss: 0.0003
T=1.2  P(ordered)=1.00
T=1.4  P(ordered)=1.00
T=1.6  P(ordered)=1.00
T=1.8  P(ordered)=1.00
T=2.0  P(ordered)=0.99
T=2.2  P(ordered)=0.71
T=2.4  P(ordered)=0.24
T=2.6  P(ordered)=0.04
T=2.8  P(ordered)=0.00
T=3.0  P(ordered)=0.00
T=3.2  P(ordered)=0.00
T=3.4  P(ordered)=0.00
estimated Tc = 2.311  (Onsager: 2.269)
```

The sampler behaves as expected: $|m|\approx1$ deep in the ordered phase, about 0.67 near $T_c$ (large finite-size fluctuations on a $16\times16$ lattice) and small at high temperature. The classifier is certain far from the transition and its probability drops through 0.5 between $T=2.2$ and $2.4$; linear interpolation gives $T_c\approx2.31$, within 2% of the exact value, from a network that never saw a single configuration between $T=1.9$ and $2.7$. The whole run, including 250 Metropolis sweeps of 920 lattices, takes on the order of a minute on one core.

What to notice:

* The network never saw a configuration between $T=1.9$ and $2.7$, yet its output crosses 0.5 close to $T_c$; it has learned an order parameter (essentially $|m|$, which circular-padded convs + ReLU + GAP can represent as $\mathrm{ReLU}(m)+\mathrm{ReLU}(-m)$).
* The global spin flip in the data generator enforces the $\mathbb Z_2$ symmetry; without it, all low-$T$ samples would have $m=+1$ (cold start) and the network could learn the sign instead.
* On a finite lattice the crossing is shifted by $O(1/L)$ and the sigmoid broadens by $O(L^{-1/\nu})$ with $\nu=1$; repeating for $L=8,16,32$ and extrapolating is Project 13.1.

### Worked example 13.12.2 — Residual connections fix gradient flow at initialisation

Why do plain deep CNNs fail to train? Look at the gradient that reaches the first layer at initialisation. We build a 30-layer plain CNN and the same network with identity shortcuts every two layers (no BatchNorm in either, default PyTorch init), and compare per-layer gradient norms.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
class Plain(nn.Module):
    def __init__(self, depth, c=16, residual=False):
        super().__init__()
        self.stem = nn.Conv2d(1, c, 3, padding=1)
        self.convs = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1) for _ in range(depth))
        self.head = nn.Linear(c, 2)
        self.residual = residual

    def forward(self, x):
        h = F.relu(self.stem(x))
        for i in range(0, len(self.convs), 2):
            out = self.convs[i + 1](F.relu(self.convs[i](h)))
            h = F.relu(h + out) if self.residual else F.relu(out)
        return self.head(h.mean((2, 3)))

torch.manual_seed(0)
x = torch.randn(32, 1, 16, 16)
y = torch.randint(0, 2, (32,))
for residual in (False, True):
    torch.manual_seed(1)
    net = Plain(30, residual=residual)
    F.cross_entropy(net(x), y).backward()
    norms = [c.weight.grad.norm().item() for c in net.convs]
    print(f"residual={residual!s:5}  first conv grad {net.stem.weight.grad.norm():.2e}  "
          f"layer 1 {norms[0]:.2e}  layer 15 {norms[14]:.2e}  layer 30 {norms[-1]:.2e}")
```

What you should see:

```text
residual=False  first conv grad 1.39e-14  layer 1 1.01e-13  layer 15 8.05e-09  layer 30 1.49e-02
residual=True   first conv grad 3.56e-02  layer 1 3.86e-02  layer 15 1.09e-01  layer 30 1.68e-01
```

In the plain network the gradient norm drops by about twelve orders of magnitude between the last and the first layers: the first layers receive essentially no learning signal ($10^{-14}$), so gradient descent cannot train them. With identity shortcuts the gradient norms stay within a factor of about five across all 30 layers.

This is the "vanishing gradient" diagnosis of [Chapter 12](12-debugging-profiling.md) applied to depth: in the plain network each layer multiplies the backward signal by a Jacobian whose typical gain is below one (PyTorch's default `kaiming_uniform_(a=sqrt(5))` init is not the variance-preserving He init for ReLU; see [Chapter 11](11-init-norm-regularization.md)), and the product over 30 layers collapses. The identity path of the residual network carries the gradient back unattenuated. BatchNorm and He initialisation also help the plain network, but only residual connections make depth >100 routinely trainable.

### Worked example 13.12.3 — A tiny U-Net for segmentation

Segmentation predicts a label per pixel, so the network must output a full-resolution map. A **U-Net** (Ronneberger et al., 2015) has a contracting encoder, an expanding decoder (transposed convs), and **skip connections** that concatenate encoder features to the decoder at matching resolution so that fine spatial detail is not lost. We segment shapes like those of Section 13.7 (foreground vs background, $24\times24$ images) under heavy noise and report the intersection-over-union (IoU).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
S = 24
yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")

def make(n, g):
    c = torch.randint(7, S - 7, (n, 2, 1, 1), generator=g)
    r = torch.randint(3, 7, (n, 1, 1), generator=g)
    dx, dy = xx - c[:, 0], yy - c[:, 1]
    kind = torch.randint(0, 3, (n, 1, 1), generator=g)
    mask = torch.where(kind == 0, dx ** 2 + dy ** 2 <= r ** 2,
           torch.where(kind == 1, (dx.abs() <= r) & (dy.abs() <= r),
                       ((dx.abs() <= r) & (dy.abs() <= 1)) | ((dy.abs() <= r) & (dx.abs() <= 1))))
    img = mask.float() + 0.8 * torch.randn(n, S, S, generator=g)
    return img.unsqueeze(1), mask.float().unsqueeze(1)

def cbr(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU())

class UNet(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        self.e1, self.e2, self.mid = cbr(1, c), cbr(c, 2 * c), cbr(2 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.d2 = cbr(4 * c, 2 * c)                      # 2c (skip) + 2c (up)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.d1 = cbr(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)                    # per-pixel logit

    def forward(self, x):
        e1 = self.e1(x)                                  # 24x24
        e2 = self.e2(F.max_pool2d(e1, 2))                # 12x12
        m = self.mid(F.max_pool2d(e2, 2))                # 6x6
        d2 = self.d2(torch.cat([e2, self.up2(m)], 1))    # 12x12
        d1 = self.d1(torch.cat([e1, self.up1(d2)], 1))   # 24x24
        return self.out(d1)

g = torch.Generator().manual_seed(1)
Xtr, Mtr = make(1000, g)
Xte, Mte = make(200, g)
net = UNet()
opt = torch.optim.Adam(net.parameters(), 2e-3)
for step in range(200):
    idx = torch.randint(0, len(Xtr), (16,))
    loss = F.binary_cross_entropy_with_logits(net(Xtr[idx]), Mtr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
net.eval()
with torch.no_grad():
    pred = (net(Xte) > 0).float()
    inter = (pred * Mte).sum((1, 2, 3)); union = ((pred + Mte) > 0).float().sum((1, 2, 3))
    thresh = (Xte > 0.5).float()                         # naive per-pixel threshold baseline
    inter_b = (thresh * Mte).sum((1, 2, 3)); union_b = ((thresh + Mte) > 0).float().sum((1, 2, 3))
print("parameters:", sum(p.numel() for p in net.parameters()))
print(f"U-Net mean IoU: {(inter / union).mean():.3f}")
print(f"threshold baseline mean IoU: {(inter_b / union_b).mean():.3f}")
```

What you should see:

```text
parameters: 29481
U-Net mean IoU: 0.775
threshold baseline mean IoU: 0.242
```

With noise of standard deviation 0.8 on a signal of amplitude 1, thresholding single pixels is hopeless (IoU 0.24): many background pixels exceed the threshold and many shape pixels fall below it. The U-Net, trained for only 200 small steps, reaches a mean IoU of about 0.78 because it aggregates evidence over its receptive field (denoising) while the skip connections restore sharp boundaries at full resolution. Training longer or with more channels pushes the IoU above 0.9. Note the per-pixel binary cross-entropy with logits: segmentation is classification at every pixel, so the losses of [Chapter 8](08-losses-optimizers.md) apply unchanged; with strong class imbalance (tiny objects), a Dice loss or a positive-class weight is often added.

### Worked example 13.12.4 — 1D CNN for phase identification from diffraction-like spectra

A powder X-ray diffraction pattern is a 1D signal with peaks at positions set by the crystal structure; strain or a different lattice parameter shifts all peaks together, and instrument effects change peak widths and the background. We simulate three "phases" with characteristic peak sets and random widths, intensities, sloped backgrounds and noise. To probe the inductive bias, we **train with small shifts** (up to ±1°) and **test with larger shifts** (up to ±4°), as if the test samples were more strained than the training ones. We compare an MLP with two 1D CNNs that differ only in their final pooling: global max pooling (fully shift-invariant) and `AdaptiveMaxPool1d(8)` (keeps coarse position).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
n_pts = 256
grid = torch.linspace(10, 80, n_pts)                       # "2 theta" in degrees
phases = [torch.tensor([22., 31., 45., 56.]),
          torch.tensor([24., 34., 41., 60.]),
          torch.tensor([22., 33., 47., 67.])]

def spectra(n, g, max_shift):
    y = torch.randint(0, 3, (n,), generator=g)
    X = torch.zeros(n, n_pts)
    for i in range(n):
        pk = phases[y[i]] + (torch.rand(1, generator=g) * 2 - 1) * max_shift     # common shift
        w = 0.4 + 0.6 * torch.rand(1, generator=g)
        amp = 0.5 + torch.rand(len(pk), generator=g)
        X[i] = (amp[:, None] * torch.exp(-0.5 * ((grid - pk[:, None]) / w) ** 2)).sum(0)
        X[i] += 0.3 * torch.rand(1, generator=g) * (grid - 10) / 70                # background
    X += 0.05 * torch.randn(X.shape, generator=g)
    return X.unsqueeze(1), y

g = torch.Generator().manual_seed(1)
Xtr, ytr = spectra(600, g, max_shift=1.0)
Xte_same, yte_same = spectra(600, g, max_shift=1.0)
Xte_big, yte_big = spectra(600, g, max_shift=4.0)

def cnn(pool):
    return nn.Sequential(nn.Conv1d(1, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
                         nn.Conv1d(16, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
                         nn.Conv1d(32, 32, 9, padding=4), nn.ReLU(),
                         nn.AdaptiveMaxPool1d(pool), nn.Flatten(), nn.Linear(32 * pool, 3))

models = {"MLP": nn.Sequential(nn.Flatten(), nn.Linear(n_pts, 64), nn.ReLU(), nn.Linear(64, 3)),
          "CNN, pool to 8": cnn(8),
          "CNN, global pool": cnn(1)}
for name, net in models.items():
    torch.manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for step in range(400):
        idx = torch.randint(0, len(Xtr), (64,))
        loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        a1 = (net(Xte_same).argmax(1) == yte_same).float().mean().item()
        a2 = (net(Xte_big).argmax(1) == yte_big).float().mean().item()
    print(f"{name:16s} params={sum(p.numel() for p in net.parameters()):6d}  "
          f"acc (shift <= 1) {a1:.3f}   acc (shift <= 4) {a2:.3f}")
```

What you should see:

```text
MLP              params= 16643  acc (shift <= 1) 1.000   acc (shift <= 4) 0.507
CNN, pool to 8   params= 14819  acc (shift <= 1) 1.000   acc (shift <= 4) 0.898
CNN, global pool params= 14147  acc (shift <= 1) 1.000   acc (shift <= 4) 0.997
```

On test data drawn like the training data, all three models are perfect: the task is easy *in distribution*. Under the larger shifts the MLP collapses to about 51% (it learned "peak at pixel 77 means phase 0", which shifts move), the CNN with 8 coarse position bins degrades to about 90% (peaks cross bin boundaries), and the CNN with global max pooling keeps 99.7%. Its convolutional filters, with a receptive field of about 60 samples (≈ 16°), respond to characteristic *spacings* between peaks, and global pooling makes the decision independent of where the pattern sits. How much translation invariance to build in is a modelling decision: global pooling is right here because a common shift carries no phase information, but it would be wrong if absolute peak positions mattered (e.g. distinguishing two phases with identical spacings but different lattice constants).

---
## 13.13 Exercises with full solutions

**Exercise 13.1 ★ — A shape tracer.** Write a function `trace_shapes(model, input_shape)` that predicts, *without running the model*, the output shape after each `Conv2d`, `MaxPool2d`, `AvgPool2d` and `ConvTranspose2d` in an `nn.Sequential`, using the formulas of Sections 13.2–13.5. Compare against real forward passes.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

def _pair(v):
    return v if isinstance(v, tuple) else (v, v)

def trace_shapes(model, shape):
    N, C, H, W = shape
    out = []
    for m in model:
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k, s, p = _pair(m.kernel_size), _pair(m.stride), _pair(m.padding)
            d = _pair(getattr(m, "dilation", 1))
            ceil = getattr(m, "ceil_mode", False)
            size = []
            for n, ki, si, pi, di in zip((H, W), k, s, p, d):
                num = n + 2 * pi - di * (ki - 1) - 1
                q = -(-num // si) if ceil else num // si
                if ceil and q * si >= n + pi:      # last window would start in the padding
                    q -= 1
                size.append(q + 1)
            H, W = size
            if isinstance(m, nn.Conv2d):
                C = m.out_channels
        elif isinstance(m, nn.ConvTranspose2d):
            k, s, p = _pair(m.kernel_size), _pair(m.stride), _pair(m.padding)
            d, op = _pair(m.dilation), _pair(m.output_padding)
            H, W = [(n - 1) * si - 2 * pi + di * (ki - 1) + oi + 1
                    for n, ki, si, pi, di, oi in zip((H, W), k, s, p, d, op)]
            C = m.out_channels
        out.append((type(m).__name__, (N, C, H, W)))
    return out

model = nn.Sequential(nn.Conv2d(3, 8, 5, stride=2, padding=1), nn.ReLU(),
                      nn.MaxPool2d(3, stride=2, ceil_mode=True),
                      nn.Conv2d(8, 16, 3, dilation=2, padding=2),
                      nn.AvgPool2d(2),
                      nn.ConvTranspose2d(16, 4, 3, stride=2, padding=1, output_padding=1))
pred = trace_shapes(model, (2, 3, 37, 50))
x = torch.randn(2, 3, 37, 50)
ok = True
for (name, shp), m in zip(pred, model):
    x = m(x)
    ok &= tuple(x.shape) == shp
    print(f"{name:16s} predicted {shp}  actual {tuple(x.shape)}")
print("all correct:", ok)
```

What you should see:

```text
Conv2d           predicted (2, 8, 18, 24)  actual (2, 8, 18, 24)
ReLU             predicted (2, 8, 18, 24)  actual (2, 8, 18, 24)
MaxPool2d        predicted (2, 8, 9, 12)  actual (2, 8, 9, 12)
Conv2d           predicted (2, 16, 9, 12)  actual (2, 16, 9, 12)
AvgPool2d        predicted (2, 16, 4, 6)  actual (2, 16, 4, 6)
ConvTranspose2d  predicted (2, 4, 8, 12)  actual (2, 4, 8, 12)
all correct: True
```

Line by line: `_pair` normalises an int or a tuple. For conv and pooling layers we apply $\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$; with `ceil_mode` we use the ceiling ($-(-a//b)$ is integer ceiling division) and then drop a last window that would *start* inside the right padding — exactly PyTorch's rule. Pooling layers have no `dilation` attribute for `AvgPool2d`, so `getattr(..., 1)` provides the default. For `ConvTranspose2d` we use the transposed formula including `output_padding`. Element-wise layers (`ReLU`) leave the shape unchanged. The first conv: $\lfloor(37+2-4-1)/2\rfloor+1=18$, $\lfloor(50+2-4-1)/2\rfloor+1=24$.

</details>

**Exercise 13.2 ★ — Parameter counts.** Derive a formula for the number of parameters of `nn.Conv2d(cin, cout, k, groups=g, bias=b)` and of `nn.ConvTranspose2d` with the same arguments. Verify on 50 random configurations.

<details markdown="1"><summary>Solution</summary>

Both layers have $c_\text{in}c_\text{out}k^2/g$ weights (the transposed conv stores $(c_\text{in}, c_\text{out}/g, k, k)$, the conv $(c_\text{out}, c_\text{in}/g,k,k)$ — the product is the same) plus $c_\text{out}$ biases if `bias=True`.

```python
import random
import torch.nn as nn

random.seed(0)
formula = lambda ci, co, k, g, b: ci * co * k * k // g + (co if b else 0)
bad = 0
for _ in range(50):
    g = random.choice([1, 2, 4, 8])
    ci, co = g * random.randint(1, 8), g * random.randint(1, 8)
    k, b = random.choice([1, 3, 5]), random.random() < 0.5
    for cls in (nn.Conv2d, nn.ConvTranspose2d):
        m = cls(ci, co, k, groups=g, bias=b)
        bad += sum(p.numel() for p in m.parameters()) != formula(ci, co, k, g, b)
print("mismatches:", bad)
```

What you should see:

```text
mismatches: 0
```

The loop draws channel counts that are multiples of the group count (otherwise the constructor raises `ValueError: in_channels must be divisible by groups`), builds both layer types and compares the actual parameter count with the formula.

</details>

**Exercise 13.3 ★ — Convolution theorem.** For circular padding, convolution becomes multiplication in Fourier space. Implement a single-channel circular cross-correlation with `torch.fft.fft2` and compare it to `F.conv2d` on a circularly padded input. Remember that PyTorch computes a *cross-correlation*.

<details markdown="1"><summary>Solution</summary>

For cross-correlation $y_{ij}=\sum_{uv}w_{uv}x_{i+u,j+v}$ (indices mod $N$), the Fourier transform gives $\hat y=\hat x\,\overline{\hat w}$ when $w$ is zero-padded to the image size and real. With a $k\times k$ kernel and padding $p=k//2$, PyTorch's output at $(i,j)$ is centred on input pixel $(i,j)$, so we roll the result by $-p$… or, equivalently, place the kernel so its centre is at the origin.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
N, k = 16, 5
x = torch.randn(N, N, dtype=torch.float64)
w = torch.randn(k, k, dtype=torch.float64)

# Reference: PyTorch conv2d with circular padding
p = k // 2
ref = F.conv2d(F.pad(x[None, None], (p, p, p, p), mode="circular"), w[None, None])[0, 0]

# FFT: embed the kernel with its centre at index (0, 0)
wk = torch.zeros(N, N, dtype=torch.float64)
wk[:k, :k] = w
wk = torch.roll(wk, shifts=(-p, -p), dims=(0, 1))
y = torch.fft.ifft2(torch.fft.fft2(x) * torch.fft.fft2(wk).conj()).real
print("max |FFT - conv2d|:", (y - ref).abs().max().item())
```

What you should see:

```text
max |FFT - conv2d|: 7.105427357601002e-15
```

We work in float64 to see machine-precision agreement. Rolling the embedded kernel by $-p$ moves its centre tap to the origin, so the correlation is centred like PyTorch's padded conv. The `.conj()` turns convolution into correlation; dropping it would correspond to the flipped kernel. For large kernels ($k\gtrsim 15$) FFT convolution is asymptotically cheaper ($O(N^2\log N)$ vs $O(N^2k^2)$), which is why Fourier Neural Operators ([Chapter 27](27-physics-informed-operators.md)) work directly in Fourier space.

</details>

**Exercise 13.4 ★ — SciPy agreement.** Show that `F.conv2d` (no padding) equals `scipy.signal.correlate2d(..., mode="valid")` and equals `scipy.signal.convolve2d` only after flipping the kernel.

<details markdown="1"><summary>Solution</summary>

```python
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import correlate2d, convolve2d

rng = np.random.default_rng(0)
x, w = rng.standard_normal((8, 9)), rng.standard_normal((3, 3))
t = F.conv2d(torch.from_numpy(x)[None, None], torch.from_numpy(w)[None, None])[0, 0].numpy()
print("vs correlate2d          :", np.abs(t - correlate2d(x, w, mode="valid")).max())
print("vs convolve2d           :", np.abs(t - convolve2d(x, w, mode="valid")).max().round(3))
print("vs convolve2d(flipped w):", np.abs(t - convolve2d(x, w[::-1, ::-1], mode="valid")).max())
```

What you should see:

```text
vs correlate2d          : 8.881784197001252e-16
vs convolve2d           : 9.295
vs convolve2d(flipped w): 1.7763568394002505e-15
```

True convolution flips the kernel in both axes; correlating with $w$ is the same as convolving with the flipped $w$. Because learned kernels can absorb the flip, deep-learning libraries skip it.

</details>

**Exercise 13.5 ★★ — Max pooling from `unfold`.** Implement `maxpool2d(x, k, s)` using `F.unfold`, and check both the values and the gradients against `F.max_pool2d` on an input without ties.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
def maxpool2d(x, k, s):
    N, C, H, W = x.shape
    Ho, Wo = (H - k) // s + 1, (W - k) // s + 1
    cols = F.unfold(x.reshape(N * C, 1, H, W), k, stride=s)   # (N*C, k*k, L)
    return cols.max(dim=1).values.view(N, C, Ho, Wo)

torch.manual_seed(0)
x1 = torch.randn(2, 3, 9, 9, requires_grad=True)
x2 = x1.detach().clone().requires_grad_(True)
y1, y2 = maxpool2d(x1, 3, 2), F.max_pool2d(x2, 3, 2)
g = torch.randn_like(y1)
y1.backward(g); y2.backward(g)
print("values equal:", torch.equal(y1, y2))
print("grads  equal:", torch.allclose(x1.grad, x2.grad))
```

What you should see:

```text
values equal: True
grads  equal: True
```

We fold the channels into the batch so `unfold` treats each channel separately (otherwise it would stack all channels of a window into one column and the max would mix channels). `max(dim=1)` takes the maximum over the $k^2$ window entries. Autograd's backward of `max` routes the gradient to the argmax, and the backward of `unfold` is `fold`, which *sums* the contributions of overlapping windows — reproducing `max_pool2d`'s gradient, including for pixels that are the max of two overlapping windows (stride 2 < kernel 3).

</details>

**Exercise 13.6 ★★ — The effective receptive field grows like $\sqrt L$.** For stacks of $L\in\{4,8,16,32\}$ stride-1 $3\times3$ convs with random Gaussian weights and no non-linearity, average $|\partial y_\text{centre}/\partial x|$ over 20 random networks, and measure the standard deviation (in pixels) of the resulting 1D profile. Compare with $\sqrt{L}$ times a constant and with the theoretical RF $2L+1$.

<details markdown="1"><summary>Solution</summary>

For a *linear* stack, $\partial y/\partial x$ is the kernel convolved with itself $L$ times; by the central limit theorem its spread grows like $\sqrt{L}$. For random kernels with zero-mean weights we look at the expected *squared* gradient, whose profile is the $L$-fold self-convolution of $|w|^2$-like profiles, hence approximately Gaussian with variance $\propto L$.

```python
import torch
import torch.nn as nn

torch.set_num_threads(1)  # small models: one thread is fastest on a shared CPU
torch.manual_seed(0)
S = 101
for L in [4, 8, 16, 32]:
    prof = torch.zeros(S)
    for trial in range(20):
        net = nn.Sequential(*[nn.Conv2d(1, 1, 3, padding=1, bias=False) for _ in range(L)])
        for m in net:
            nn.init.normal_(m.weight)
        x = torch.zeros(1, 1, S, S, requires_grad=True)
        net(x)[0, 0, S // 2, S // 2].backward()
        g2 = x.grad[0, 0] ** 2
        prof += g2.sum(0) / g2.sum()                  # marginal along columns, normalised
    prof /= 20
    pos = torch.arange(S) - S // 2
    std = (prof * pos ** 2).sum().sqrt().item()
    print(f"L={L:2d}  theoretical RF={2 * L + 1:3d}  ERF std={std:5.2f}  std/sqrt(L)={std / L ** 0.5:.3f}")
```

What you should see:

```text
L= 4  theoretical RF=  9  ERF std= 1.72  std/sqrt(L)=0.858
L= 8  theoretical RF= 17  ERF std= 2.72  std/sqrt(L)=0.962
L=16  theoretical RF= 33  ERF std= 3.51  std/sqrt(L)=0.877
L=32  theoretical RF= 65  ERF std= 5.01  std/sqrt(L)=0.885
```

The ratio std$/\sqrt L$ stays roughly constant (0.86–0.96, the scatter coming from averaging over only 20 random networks) while the theoretical RF grows linearly from 9 to 65 pixels: deep stacks "see" a large region in principle, but most of the gradient mass sits in a Gaussian blob of width $\propto\sqrt L$. Pixels near the edge of the theoretical RF have exponentially small influence. Repeat with ReLU and residual connections to see how the shape changes.

</details>

**Exercise 13.7 ★★ — MobileNetV2 inverted residual.** Implement the inverted residual block of MobileNetV2 (Sandler et al., 2018): $1\times1$ expand by factor $t$ → BN → ReLU6 → $3\times3$ depthwise (stride $s$) → BN → ReLU6 → $1\times1$ project (linear, no activation) → BN, with a residual connection only when $s=1$ and $c_\text{in}=c_\text{out}$. Count its parameters for $c_\text{in}=c_\text{out}=32$, $t=6$, and compare with a BasicBlock of the same width.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride=1, t=6):
        super().__init__()
        hid = cin * t
        self.use_res = stride == 1 and cin == cout
        self.block = nn.Sequential(
            nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
            nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
            nn.Conv2d(hid, cout, 1, bias=False), nn.BatchNorm2d(cout))     # linear bottleneck

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out

count = lambda m: sum(p.numel() for p in m.parameters())
ir = InvertedResidual(32, 32)
basic = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                      nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32))
print("inverted residual params:", count(ir), "| basic block params:", count(basic))
x = torch.randn(2, 32, 16, 16)
print("stride 1:", tuple(ir(x).shape), "residual:", ir.use_res)
ir2 = InvertedResidual(32, 64, stride=2)
print("stride 2:", tuple(ir2(x).shape), "residual:", ir2.use_res)
```

What you should see:

```text
inverted residual params: 14848 | basic block params: 18560
stride 1: (2, 32, 16, 16) residual: True
stride 2: (2, 64, 8, 8) residual: False
```

Count: expand $32\cdot192=6144$, BN $2\cdot192=384$, depthwise $192\cdot9=1728$, BN 384, project $192\cdot32=6144$, BN 64; total 14,848. Even though the block works internally with 192 channels (six times wider than the basic block), it has fewer parameters, because the only spatial conv is depthwise. The projection is *linear* (no ReLU) because a ReLU in a narrow bottleneck destroys information (the "linear bottleneck" argument of the paper).

</details>

**Exercise 13.8 ★★ — Reproduce `padding='same'` for an even kernel.** For `kernel_size=4`, PyTorch's `'same'` pads 1 pixel on the left/top and 2 on the right/bottom. Verify this by reproducing the output with `F.pad` and `padding=0`. What happens with `dilation=3`?

<details markdown="1"><summary>Solution</summary>

The total padding needed is $d(k-1)$; PyTorch puts $\lfloor d(k-1)/2\rfloor$ on the left and the rest on the right.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.randn(1, 2, 11, 11)
for d in (1, 3):
    conv = nn.Conv2d(2, 3, 4, padding="same", dilation=d)
    total = d * (4 - 1)
    left, right = total // 2, total - total // 2
    manual = F.conv2d(F.pad(x, (left, right, left, right)), conv.weight, conv.bias, dilation=d)
    print(f"dilation={d}: pad left={left} right={right}  shape {tuple(conv(x).shape)}  "
          f"match={torch.allclose(conv(x), manual, atol=1e-6)}")
```

What you should see:

```text
dilation=1: pad left=1 right=2  shape (1, 3, 11, 11)  match=True
dilation=3: pad left=4 right=5  shape (1, 3, 11, 11)  match=True
```

`F.pad` takes padding as (left, right, top, bottom) for the last two dimensions. With the asymmetric pads the "valid" conv reproduces the `'same'` output exactly. Asymmetric padding means a model with even kernels is not centred: the output pixel $(i,j)$ is aligned with input pixel $(i+0.5,j+0.5)$ — another reason odd kernels are standard.

</details>

**Exercise 13.9 ★★ — Fold BatchNorm into the convolution.** At inference, `conv → BN` can be replaced by a single conv with modified weight and bias. Derive the formula, implement `fuse(conv, bn)` and check that it matches in eval mode.

<details markdown="1"><summary>Solution</summary>

In eval mode, $\mathrm{BN}(z)=\gamma\frac{z-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$ per channel, with running $\mu,\sigma^2$. With $z=w*x+b$ and $a=\gamma/\sqrt{\sigma^2+\epsilon}$: $\mathrm{BN}(z)=(a\,w)*x+a(b-\mu)+\beta$. So $w'=a_o w_{o,\dots}$ and $b'=a(b-\mu)+\beta$.

```python
import torch
import torch.nn as nn

def fuse(conv, bn):
    a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                      conv.padding, conv.dilation, conv.groups, bias=True)
    b = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
    with torch.no_grad():
        fused.weight.copy_(conv.weight * a.view(-1, 1, 1, 1))
        fused.bias.copy_(a * (b - bn.running_mean) + bn.bias)
    return fused

torch.manual_seed(0)
conv, bn = nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8)
model = nn.Sequential(conv, bn)
model.train()
for _ in range(20):                                   # populate running statistics
    model(torch.randn(16, 3, 10, 10) * 2 + 1)
with torch.no_grad():                                 # make gamma, beta non-trivial
    bn.weight.uniform_(0.5, 1.5); bn.bias.uniform_(-1, 1)
model.eval()
x = torch.randn(4, 3, 10, 10)
f = fuse(conv, bn)
print("max |fused - original|:", (f(x) - model(x)).abs().max().item())
model.train()
print("in train mode they differ:", (f(x) - model(x)).abs().max().item() > 1e-3)
```

What you should see:

```text
max |fused - original|: 4.76837158203125e-07
in train mode they differ: True
```

`a` has one entry per output channel and scales the corresponding slice of the weight. Fusion is only valid in eval mode, where BN is an affine map with fixed statistics; in train mode BN uses the current batch's statistics, so the outputs differ. Fusion saves a full pass over the activation memory and is done automatically by deployment tools ([Chapter 26](26-deployment.md)).

</details>

**Exercise 13.10 ★★ — The frozen-BatchNorm bug.** Show that freezing all parameters with `requires_grad_(False)` does *not* stop BN running statistics from changing during `model.train()` forward passes. Write `set_bn_eval(model)` that fixes it, and confirm.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn

def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU())
net.requires_grad_(False)
before = net[1].running_mean.clone()

net.train()
net(torch.randn(8, 1, 6, 6) + 3.0)                   # shifted target-domain data
print("changed despite frozen params:", not torch.equal(before, net[1].running_mean))

net[1].running_mean.copy_(before)
net.train(); set_bn_eval(net)
net(torch.randn(8, 1, 6, 6) + 3.0)
print("changed after set_bn_eval    :", not torch.equal(before, net[1].running_mean))
print("num_batches_tracked:", net[1].num_batches_tracked.item())
```

What you should see:

```text
changed despite frozen params: True
changed after set_bn_eval    : False
num_batches_tracked: 1
```

Running statistics are buffers updated inside `forward` whenever `module.training` is true; `requires_grad` is irrelevant to them. `set_bn_eval` must be called *after* every `model.train()` (which recursively sets `training=True`), e.g. by overriding `train()` in your model. The counter shows only the first (buggy) pass was tracked. `_BatchNorm` is the common base class of `BatchNorm1d/2d/3d` (and `SyncBatchNorm`).

</details>

**Exercise 13.11 ★★★ — Shift equivariance and anti-aliasing.** Build a random network with a stride-2 conv and global pooling, and measure how much its output changes when the input is circularly shifted by 1 pixel versus 2 pixels. Then insert a blur before the subsampling (BlurPool: stride-1 conv, $[1,2,1]^\top[1,2,1]/16$ depthwise blur with stride 2) and repeat.

<details markdown="1"><summary>Solution</summary>

With circular padding, a stride-2 network is exactly equivariant to shifts that are multiples of 2, but not to odd shifts: the subsampling grid picks different pixels. Blurring first removes high frequencies that alias.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BlurPool(nn.Module):
    def __init__(self, c):
        super().__init__()
        k = torch.tensor([1., 2., 1.])
        self.register_buffer("k", (k[:, None] * k[None, :] / 16).expand(c, 1, 3, 3).clone())
        self.c = c
    def forward(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.k, stride=2, groups=self.c)

def make(blur):
    torch.manual_seed(0)
    c = lambda ci, co, s: nn.Conv2d(ci, co, 3, stride=s, padding=1, padding_mode="circular")
    down = [c(16, 16, 1), nn.ReLU(), BlurPool(16)] if blur else [c(16, 16, 2), nn.ReLU()]
    return nn.Sequential(c(1, 16, 1), nn.ReLU(), *down, c(16, 32, 1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())

torch.manual_seed(1)
x = torch.randn(64, 1, 32, 32)
x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="circular"), 3, 1)   # mildly smooth inputs
for blur in (False, True):
    net = make(blur).eval()
    with torch.no_grad():
        y = net(x)
        for s in (1, 2):
            ys = net(torch.roll(x, s, dims=3))
            rel = ((ys - y).norm(dim=1) / y.norm(dim=1)).mean().item()
            print(f"blur={blur!s:5}  shift={s}  relative change of pooled features: {rel:.2e}")
```

What you should see:

```text
blur=False  shift=1  relative change of pooled features: 2.46e-02
blur=False  shift=2  relative change of pooled features: 5.30e-08
blur=True   shift=1  relative change of pooled features: 8.13e-04
blur=True   shift=2  relative change of pooled features: 5.79e-08
```

Without blurring, a 1-pixel shift changes the pooled features by about 2.5%, while a 2-pixel shift (a multiple of the stride) leaves them unchanged up to round-off ($5\times10^{-8}$). With BlurPool, the 1-pixel change drops by a factor of 30, to 0.08%. Note that the BlurPool variant computes the conv at stride 1 *before* subsampling, which costs 4× more FLOPs in that layer; Zhang (2019) found the accuracy and robustness gains worth it.

</details>

**Exercise 13.12 ★★★ — A custom convolution `autograd.Function`.** Implement `MyConv2d.apply(x, w, b, stride, padding)` whose `forward` calls `F.conv2d` and whose `backward` computes the three gradients with `F.conv_transpose2d`, `torch.nn.grad.conv2d_weight` and a sum. Handle `output_padding` correctly for any input size. Verify with `torch.autograd.gradcheck` in float64.

<details markdown="1"><summary>Solution</summary>

The transposed conv may need `output_padding` to recover the exact input size: compute the size it would produce without it and add the difference.

```python
import torch
import torch.nn.functional as F
from torch.autograd import Function, gradcheck

class MyConv2d(Function):
    @staticmethod
    def forward(ctx, x, w, b, stride, padding):
        ctx.save_for_backward(x, w)
        ctx.stride, ctx.padding = stride, padding
        return F.conv2d(x, w, b, stride=stride, padding=padding)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        s, p = ctx.stride, ctx.padding
        k = w.shape[-1]
        H, W = x.shape[-2:]
        base = [(n - 1) * s - 2 * p + k for n in g.shape[-2:]]      # size without output_padding
        op = (H - base[0], W - base[1])
        gx = F.conv_transpose2d(g, w, stride=s, padding=p, output_padding=op)
        gw = torch.nn.grad.conv2d_weight(x, w.shape, g, stride=s, padding=p)
        gb = g.sum((0, 2, 3))
        return gx, gw, gb, None, None

torch.set_num_threads(1)
torch.manual_seed(0)
for H in (7, 8):
    x = torch.randn(1, 2, H, H, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 2, 3, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(3, dtype=torch.float64, requires_grad=True)
    ok = gradcheck(lambda x, w, b: MyConv2d.apply(x, w, b, 2, 1), (x, w, b))
    same = torch.allclose(MyConv2d.apply(x, w, b, 2, 1), F.conv2d(x, w, b, stride=2, padding=1))
    print(f"H={H}: gradcheck={ok}, forward matches={same}")
```

What you should see:

```text
H=7: gradcheck=True, forward matches=True
H=8: gradcheck=True, forward matches=True
```

`ctx.save_for_backward` keeps the input and weight. The non-tensor arguments (stride, padding) get `None` gradients. For $H=7$ and $H=8$ the stride-2 output is 4 in both cases; the transposed conv without output padding gives $(4-1)\cdot2-2+3=7$, so $H=8$ needs `output_padding=1`. `gradcheck` compares the analytic Jacobian-vector products with finite differences in float64 ([Chapter 5](05-autograd-advanced.md)).

</details>

**Exercise 13.13 ★★★ — Rotation-invariant features with a C4 group convolution.** A *group-equivariant* CNN (Cohen & Welling, 2016) shares weights across rotations as well as translations. Build a layer that applies the same kernel at four 90° rotations (`torch.rot90`), takes the maximum over the four orientations, and is followed by global average pooling. Verify that the pooled features are exactly invariant to 90° rotations of the input, while an ordinary conv + GAP is not.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class C4MaxConv(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.w = nn.Parameter(torch.randn(cout, cin, k, k) / k)
        self.k = k
    def forward(self, x):
        outs = [F.conv2d(x, torch.rot90(self.w, r, dims=(2, 3)), padding=self.k // 2) for r in range(4)]
        return torch.stack(outs, 0).amax(0)               # max over orientations

torch.manual_seed(0)
x = torch.randn(3, 1, 20, 20)
xr = torch.rot90(x, 1, dims=(2, 3))
c4 = C4MaxConv(1, 8)
plain = nn.Conv2d(1, 8, 5, padding=2)
with torch.no_grad():
    f = lambda m, t: F.relu(m(t)).mean((2, 3))
    print("C4  : max |f(rot x) - f(x)| =", (f(c4, xr) - f(c4, x)).abs().max().item())
    print("plain: max |f(rot x) - f(x)| =", round((f(plain, xr) - f(plain, x)).abs().max().item(), 4))
    fm, fmr = c4(x), c4(xr)
    print("C4 feature map is rotation-equivariant:", torch.allclose(torch.rot90(fm, 1, dims=(2, 3)), fmr, atol=1e-5))
```

What you should see:

```text
C4  : max |f(rot x) - f(x)| = 2.384185791015625e-07
plain: max |f(rot x) - f(x)| = 0.0359
C4 feature map is rotation-equivariant: True
```

Rotating the input by 90° rotates every conv response, and permutes which of the four rotated kernels produces which response; the maximum over orientations is therefore rotated but otherwise unchanged (equivariance), and after global pooling the features are invariant. Zero padding is symmetric under 90° rotations of a square image, so the equivariance is exact up to float round-off. A plain conv has no such guarantee. For crystals and molecules, the analogous construction with continuous rotations gives the E(3)-equivariant networks of [Chapter 17](17-graph-neural-networks.md) and [Chapter 28](28-ml-interatomic-potentials.md).

</details>

**Exercise 13.14 ★ — Counting MACs with hooks.** Use forward hooks to count the multiply-accumulates of every `Conv2d` and `Linear` layer of the ResNet-18 from Section 13.8 for a $224\times224$ input.

<details markdown="1"><summary>Solution</summary>

For a conv, MACs = (output elements) × ($c_\text{in}/g\cdot k_Hk_W$); for a linear layer, (batch) × in × out. A hook sees the output, so it can compute this directly.

```python
import torch
import torch.nn as nn

def resnet18():
    def block(ci, co, s):
        down = None if (s == 1 and ci == co) else nn.Sequential(nn.Conv2d(ci, co, 1, s, bias=False), nn.BatchNorm2d(co))
        class B(nn.Module):
            def __init__(self):
                super().__init__()
                self.c1, self.b1 = nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co)
                self.c2, self.b2 = nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co)
                self.down = down
            def forward(self, x):
                idt = x if self.down is None else self.down(x)
                return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + idt)
        return B()
    layers = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
    ci = 64
    for co, s in [(64, 1), (128, 2), (256, 2), (512, 2)]:
        layers += [block(ci, co, s), block(co, co, 1)]; ci = co
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1000))

total = {"conv": 0, "linear": 0}
def hook(m, inp, out):
    if isinstance(m, nn.Conv2d):
        total["conv"] += out.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
    else:
        total["linear"] += inp[0].shape[0] * m.in_features * m.out_features

net = resnet18().eval()
print("params:", sum(p.numel() for p in net.parameters()))
for m in net.modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.register_forward_hook(hook)
with torch.no_grad():
    net(torch.randn(1, 3, 224, 224))
print(f"conv MACs: {total['conv'] / 1e9:.3f} G, linear MACs: {total['linear'] / 1e6:.3f} M")
```

What you should see:

```text
params: 11689512
conv MACs: 1.814 G, linear MACs: 0.512 M
```

The parameter count confirms this compact re-implementation is the same network as in Section 13.8. About 1.8 GMACs (often quoted as "1.8 GFLOPs", although one MAC is two FLOPs) are almost entirely in convolutions; the final linear layer costs only 0.5 M. This is why CNNs are compute-bound and small in parameters, the opposite of large fully connected layers.

</details>

---
## 13.14 Projects

!!! example "Project 13.1 — Finite-size scaling of a learned order parameter (science)"
    Extend Worked example 13.12.1 to lattice sizes $L=8,16,32,48$ (use more Metropolis sweeps near $T_c$, or a Wolff cluster algorithm you implement yourself). For each $L$, train the circularly padded CNN and extract the temperature $T^*(L)$ where $P(\text{ordered})=0.5$ and the width of the transition. Fit $T^*(L)=T_c+aL^{-1/\nu}$ and estimate $T_c$ and $\nu$; compare with Onsager's $T_c=2.269$ and $\nu=1$. Then train on the square-lattice model and *test* on the triangular-lattice Ising model (implemented with a hexagonal neighbour stencil): does the network transfer? Deliverables: a plot of $P(\text{ordered})$ vs $T$ for all $L$, the scaling collapse, and a one-page discussion of what the network learned (inspect its first-layer filters and compare its output with $|m|$).

!!! example "Project 13.2 — Defect segmentation in synthetic micrographs"
    Simulate atomic-resolution micrographs: a 2D lattice of Gaussian "atoms" (square or hexagonal), with vacancies, substitutional atoms of different brightness, and a dislocation or grain boundary; add Poisson shot noise and a slowly varying background. Train a U-Net (Section 13.12.3) to output per-pixel classes (perfect lattice, vacancy, substitution, boundary). Report per-class IoU, study how performance degrades with dose (noise), and test generalisation to a lattice constant not seen in training. Stretch goal: make the network equivariant to 90° rotations (Exercise 13.13) and compare data efficiency.

!!! example "Project 13.3 — Re-implement and audit a modern CNN"
    Implement ConvNeXt-Tiny (depths 3-3-9-3, widths 96-192-384-768, patchify stem, LayerNorm, layer scale, stochastic depth) from the paper alone, and check your parameter count against the published value (about 28.6 M). Then do a scaled-down ablation on a synthetic dataset you design (for example 10 shape classes with texture and colour variation, $64\times64$): replace, one at a time, the $7\times7$ depthwise conv by $3\times3$, LayerNorm by BatchNorm, GELU by ReLU, and report accuracy with 3 seeds each and confidence intervals ([Chapter 31](31-research-engineering.md)).

!!! example "Project 13.4 — 3D CNN surrogate for an energy functional"
    Generate random periodic densities $\rho(\mathbf r)$ on a $16^3$ grid (sums of Gaussians), and compute a target functional such as the electrostatic Hartree energy $E_H=\tfrac12\int\!\!\int\rho(\mathbf r)\rho(\mathbf r')/|\mathbf r-\mathbf r'|$ (evaluate it exactly with an FFT Poisson solver: $\hat\phi(\mathbf k)=4\pi\hat\rho/k^2$). Train a 3D CNN with circular padding to predict $E_H$, and use autograd to obtain the functional derivative $\delta E/\delta\rho$ (the potential). Compare the learned potential with the exact $\phi$. Discuss why the receptive field matters for a long-range functional and how you would fix it (dilations, Fourier layers, [Chapter 27](27-physics-informed-operators.md)).

---

## 13.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| CNNs are not truly shift-invariant (aliasing from strides and pooling) and are sensitive to small transformations | Anti-aliased downsampling, adaptive polyphase sampling, group-equivariant and steerable CNNs, provable invariance | CVPR, ICCV, NeurIPS, ICML |
| Do convolutions still matter when transformers scale? Which inductive biases help at which data scale? | Controlled comparisons with matched training recipes (ConvNeXt vs ViT), hybrid conv-attention models, scaling-law studies for CNNs | ICLR, NeurIPS, CVPR, TMLR |
| Long-range dependencies on large scientific grids (climate, turbulence, cosmology, electron densities) without quadratic cost | Large-kernel and dilated convs, FFT/spectral layers, multigrid U-Nets, state-space models on grids | NeurIPS, ICML, JCP, PRL/PRX, Nature Machine Intelligence |
| Physical symmetries beyond translations (rotations, reflections, gauge symmetries on lattices) | Group convolutions, $E(n)$-steerable kernels, gauge-equivariant CNNs for lattice field theory | ICML, NeurIPS, PRD, PRL |
| Reliable interpretation of CNN decisions for scientific discovery | Sanity-checked attribution, concept-based explanations, symbolic distillation of learned filters | NeurIPS, ICLR, Nature Communications, PNAS |

---

## 13.16 Summary

* A convolution is a linear map that is local, shares weights across positions and commutes with translations; PyTorch computes a cross-correlation with weight shape $(C_\text{out}, C_\text{in}/g, k_H, k_W)$ on NCHW tensors.
* Output length: $\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$; transposed conv: $(n-1)s-2p+d(k-1)+\text{output\_padding}+1$. `padding='same'` needs stride 1; padding mode matters (circular for periodic physics grids).
* Convolution = im2col + GEMM; its backward pass is a transposed convolution (input gradient) and a correlation of inputs with output gradients (weight gradient).
* Grouped, depthwise, separable and $1\times1$ convs trade channel mixing for cost; FLOPs are not wall-clock time.
* Pooling summarises neighbourhoods; adaptive/global average pooling makes networks size-agnostic; strided convs are the modern default downsampler.
* Receptive fields grow as $r_l=r_{l-1}+d_l(k_l-1)j_{l-1}$; the effective receptive field is much smaller (Gaussian, $\propto\sqrt L$).
* Residual connections give gradients an identity path; our ResNet-18/50 match the reference parameter counts (11,689,512 and 25,557,032).
* Transfer learning: freeze or fine-tune with discriminative LRs, keep pretrained BN statistics under control, match the preprocessing.
* Hooks give feature maps, saliency and Grad-CAM; validate explanations against ground truth.

**Quiz:** [100 questions on this chapter](../quizzes/13-cnns-quiz.md)

**Further reading:**

* PyTorch documentation: `torch.nn` — Convolution layers, Pooling layers, `torch.nn.functional.conv2d`, `torch.nn.Unfold`; tutorial "Channels Last Memory Format in PyTorch" (pytorch.org/tutorials); "Transfer Learning for Computer Vision Tutorial" (pytorch.org/tutorials).
* Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied to document recognition", Proc. IEEE (1998).
* A. Krizhevsky, I. Sutskever, G. Hinton, "ImageNet classification with deep convolutional neural networks", NeurIPS (2012).
* K. Simonyan, A. Zisserman, "Very deep convolutional networks for large-scale image recognition" (VGG), ICLR (2015).
* K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition", CVPR (2016); "Identity mappings in deep residual networks", ECCV (2016).
* V. Dumoulin, F. Visin, "A guide to convolution arithmetic for deep learning", arXiv (2016).
* W. Luo, Y. Li, R. Urtasun, R. Zemel, "Understanding the effective receptive field in deep convolutional neural networks", NeurIPS (2016).
* O. Ronneberger, P. Fischer, T. Brox, "U-Net: convolutional networks for biomedical image segmentation", MICCAI (2015).
* A. Howard et al., "MobileNets" (2017); M. Sandler et al., "MobileNetV2: inverted residuals and linear bottlenecks", CVPR (2018).
* J. Hu, L. Shen, G. Sun, "Squeeze-and-excitation networks", CVPR (2018).
* R. Zhang, "Making convolutional networks shift-invariant again", ICML (2019).
* Z. Liu et al., "A ConvNet for the 2020s" (ConvNeXt), CVPR (2022).
* T. Cohen, M. Welling, "Group equivariant convolutional networks", ICML (2016).
* R. Selvaraju et al., "Grad-CAM: visual explanations from deep networks via gradient-based localization", ICCV (2017).
* J. Carrasquilla, R. Melko, "Machine learning phases of matter", Nature Physics 13, 431 (2017).
