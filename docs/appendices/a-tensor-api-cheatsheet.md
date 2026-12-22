# Appendix A — Tensor and nn API cheat sheet

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

A compact reference to the PyTorch 2.x APIs used throughout the course, organised by task. Every row has a one-line example; shapes are written as `(B, C, H, W)` etc. In the examples `x`, `y` are tensors, `m` is an `nn.Module`, `opt` an optimizer. The chapter that explains each group in depth is linked in its heading. Three runnable "cookbook" blocks at the end check the most error-prone rows; [Appendix B](b-error-catalogue.md) lists what goes wrong when they are misused.

---

## A.1 Creating tensors ([Chapter 2](../chapters/02-tensors-basics.md))

| Task | API | Example |
|---|---|---|
| From Python data | `torch.tensor` | `torch.tensor([[1., 2.], [3., 4.]])` |
| Zeros / ones / constant | `zeros`, `ones`, `full` | `torch.full((2, 3), 7.0)` |
| Same shape/dtype/device as `x` | `*_like` | `torch.zeros_like(x)` |
| Uninitialized (write before read!) | `empty` | `torch.empty(1000)` |
| Ranges | `arange`, `linspace`, `logspace` | `torch.linspace(0, 1, 5)` |
| Identity / diagonal | `eye`, `diag` | `torch.diag(torch.tensor([1., 2.]))` |
| Grids | `meshgrid` | `X, Y = torch.meshgrid(a, b, indexing="ij")` |
| From NumPy (shares memory) | `from_numpy` | `torch.from_numpy(arr)` |
| Copying conversion | `as_tensor(..., dtype=)` | `torch.as_tensor(arr, dtype=torch.float32)` |
| To NumPy (CPU, no grad) | `.numpy()` | `x.detach().cpu().numpy()` |
| To Python | `.item()`, `.tolist()` | `loss.item()` |
| Random uniform / normal | `rand`, `randn` | `torch.randn(3, 4)` |
| Random integers / permutation | `randint`, `randperm` | `torch.randint(0, 10, (5,))` |
| Sampling from weights | `multinomial` | `torch.multinomial(p, 3, replacement=True)` |

## A.2 Dtypes, devices and precision ([Chapters 2](../chapters/02-tensors-basics.md), [6](../chapters/06-numerics-linalg.md))

| Dtype | Bits | Significant bits | Max | Typical use |
|---|---|---|---|---|
| `torch.float32` (`float`) | 32 | 24 | $3.4\times10^{38}$ | default for parameters and activations |
| `torch.float64` (`double`) | 64 | 53 | $1.8\times10^{308}$ | scientific references, gradcheck, GPs |
| `torch.float16` (`half`) | 16 | 11 | 65504 | mixed precision on GPUs (needs loss scaling) |
| `torch.bfloat16` | 16 | 8 | $3.4\times10^{38}$ | mixed precision without loss scaling |
| `torch.int64` (`long`) | 64 | — | $9.2\times10^{18}$ | indices, class labels |
| `torch.bool` | 8 | — | — | masks |
| `torch.complex64` / `complex128` | 64 / 128 | — | — | FFTs, quantum and tight-binding models |

| Task | API | Example |
|---|---|---|
| Convert dtype | `.to(dtype)`, `.float()`, `.double()`, `.long()` | `x.to(torch.float64)` |
| Move device | `.to(device)` | `x.to("cuda", non_blocking=True)` |
| Query | `.dtype`, `.device`, `.shape`, `.ndim`, `.numel()` | `x.shape` |
| Set default float dtype | `torch.set_default_dtype` | `torch.set_default_dtype(torch.float64)` |
| Promotion rule | `torch.result_type` | `torch.result_type(torch.tensor(1), 1.0)` → `float32` |
| Format limits | `torch.finfo`, `torch.iinfo` | `torch.finfo(torch.float16).max` |
| Pick a device | `torch.cuda.is_available()` | `dev = "cuda" if torch.cuda.is_available() else "cpu"` |
| Mixed precision | `torch.autocast` | `with torch.autocast("cuda", dtype=torch.bfloat16): ...` |

## A.3 Shapes and views ([Chapter 3](../chapters/03-tensors-advanced.md))

| Task | API | Example | Copies? |
|---|---|---|---|
| Reshape (view if possible) | `reshape` | `x.reshape(B, -1)` | only if needed |
| Reshape, never copy | `view` | `x.view(B, -1)` | never (errors if impossible) |
| Make contiguous | `contiguous` | `x.t().contiguous()` | if not contiguous |
| Swap two dims | `transpose`, `.T` (2-D), `.mT` | `x.transpose(1, 2)` | no (view) |
| Reorder all dims | `permute` | `img.permute(2, 0, 1)` (HWC→CHW) | no |
| Add / remove size-1 dims | `unsqueeze`, `squeeze`, `None` | `x[:, None]`, `x.squeeze(-1)` | no |
| Flatten / unflatten | `flatten`, `unflatten` | `x.flatten(1)`; `x.unflatten(1, (H, W))` | view if possible |
| Broadcast without copying | `expand` | `x.expand(4, -1)` | no (stride 0) |
| Tile by copying | `repeat`, `repeat_interleave` | `x.repeat(2, 1)` | yes |
| Join along existing dim | `cat` | `torch.cat([a, b], dim=0)` | yes |
| Join along new dim | `stack` | `torch.stack([a, b])` | yes |
| Split | `split`, `chunk`, `unbind` | `q, k, v = x.chunk(3, dim=-1)` | no |
| Strides / storage checks | `stride()`, `is_contiguous()`, `data_ptr()` | `x.stride()` | — |

**Broadcasting rule:** align shapes from the right; each pair of sizes must be equal or one of them 1; missing leading dimensions count as 1.

## A.4 Indexing, masking and scatter/gather ([Chapter 3](../chapters/03-tensors-advanced.md))

| Task | API | Example |
|---|---|---|
| Basic slicing (view) | `x[a:b, ::2]` | `x[:, -1]` |
| Boolean mask (copy) | `x[mask]` | `x[x > 0]` |
| Integer ("fancy") indexing (copy) | `x[idx]` | `x[torch.tensor([0, 2])]` |
| Select along a dim | `index_select` | `x.index_select(0, idx)` |
| Pick one element per row | `gather` | `logp.gather(1, y[:, None])` |
| Same, with broadcasting semantics | `take_along_dim` | `torch.take_along_dim(x, idx, dim=1)` |
| Write by index | `scatter_`, `index_put_` | `z.scatter_(1, y[:, None], 1.0)` (one-hot) |
| Accumulate by index | `index_add_`, `scatter_add_`, `scatter_reduce` | `out.index_add_(0, dst, msg)` (GNN sum) |
| Conditional choice | `where` | `torch.where(m, a, b)` |
| Fill by mask | `masked_fill` | `scores.masked_fill(~mask, float("-inf"))` |
| Nonzero positions | `nonzero`, `argwhere` | `mask.nonzero(as_tuple=True)` |
| Unique values / counts | `unique`, `bincount` | `torch.bincount(labels, minlength=K)` |
| Sort / top-k | `sort`, `argsort`, `topk`, `kthvalue` | `torch.kthvalue(s, k).values` |
| Search sorted | `searchsorted`, `bucketize` | `torch.bucketize(x, edges)` |
| Triangular indices | `triu_indices`, `tril` | `i, j = torch.triu_indices(N, N, 1)` |

## A.5 Arithmetic, reductions and special functions ([Chapters 2](../chapters/02-tensors-basics.md), [6](../chapters/06-numerics-linalg.md))

| Task | API | Example |
|---|---|---|
| Reductions | `sum`, `mean`, `prod`, `amax`, `amin` | `x.mean(dim=0, keepdim=True)` |
| Variance / std | `var`, `std` (`correction=1` default) | `x.var(-1, unbiased=False)` (LayerNorm) |
| Max with indices | `max`, `argmax` | `vals, idx = x.max(dim=1)` |
| Cumulative | `cumsum`, `cumprod`, `cummax` | `p.cumsum(-1)` |
| Stable log-sum-exp | `logsumexp` | `torch.logsumexp(z, dim=-1)` |
| Softmax family | `softmax`, `log_softmax` | `z.log_softmax(-1)` |
| Safe special functions | `log1p`, `expm1`, `xlogy`, `special.*` | `torch.xlogy(p, p)` (0·log 0 = 0) |
| Clamp | `clamp`, `clamp_min` | `p.clamp_min(1e-12).log()` |
| Rounding | `round`, `floor`, `trunc` | `torch.round(w / s)` |
| Comparison | `allclose`, `isclose`, `equal` | `torch.allclose(a, b, atol=1e-6)` |
| Testing | `torch.testing.assert_close` | `assert_close(out, ref)` |
| Finite checks | `isfinite`, `isnan`, `nan_to_num` | `torch.isfinite(loss).all()` |
| Einstein summation | `einsum` | `torch.einsum("bij,bjk->bik", a, b)` |
| Distances | `cdist`, `pdist` | `torch.cdist(x, y)` |

## A.6 Linear algebra, FFT and complex numbers ([Chapter 6](../chapters/06-numerics-linalg.md))

| Task | API | Example |
|---|---|---|
| Matrix product (batched, broadcast) | `@`, `matmul`, `bmm` | `a @ b` |
| Solve $Ax=b$ (prefer to `inv`) | `linalg.solve` | `torch.linalg.solve(A, b)` |
| Inverse / pseudo-inverse | `linalg.inv`, `linalg.pinv` | `torch.linalg.inv(H)` |
| Cholesky + solve | `linalg.cholesky`, `cholesky_solve` | `torch.cholesky_solve(b, L)` |
| Symmetric/Hermitian eigen (ascending) | `linalg.eigh`, `eigvalsh` | `w, V = torch.linalg.eigh(H)` |
| General eigen | `linalg.eig` | `torch.linalg.eig(A)` |
| SVD / QR | `linalg.svd`, `linalg.qr` | `U, S, Vh = torch.linalg.svd(A, full_matrices=False)` |
| Log-determinant (stable) | `linalg.slogdet` | `torch.linalg.slogdet(A).logabsdet` |
| Norms | `linalg.norm`, `vector_norm`, `matrix_norm` | `torch.linalg.vector_norm(x, dim=-1)` |
| Matrix exponential | `linalg.matrix_exp` | `torch.linalg.matrix_exp(-1j * H * t)` |
| Kronecker product | `kron` | `torch.kron(sz, sz)` |
| Real FFT and inverse | `fft.rfft`, `fft.irfft(n=)` | `torch.fft.irfft(X, n=N)` |
| Full / N-d FFT, frequencies | `fft.fft`, `fft.fftn`, `fft.fftfreq` | `torch.fft.rfftfreq(N, d=dx)` |
| Complex parts | `.real`, `.imag`, `.abs()`, `.angle()`, `.conj()` | `torch.angle(z)` |
| Build complex | `torch.complex`, `polar` | `torch.polar(r, theta)` |

## A.7 Random numbers and distributions ([Chapters 6](../chapters/06-numerics-linalg.md), [31](../chapters/31-research-engineering.md))

| Task | API | Example |
|---|---|---|
| Global seed (CPU and CUDA) | `manual_seed` | `torch.manual_seed(0)` |
| Independent stream | `Generator` | `g = torch.Generator().manual_seed(1); torch.randn(3, generator=g)` |
| Save / restore RNG state | `get_rng_state`, `set_rng_state` | `s = torch.get_rng_state()` |
| Determinism | `use_deterministic_algorithms` | `torch.use_deterministic_algorithms(True)` |
| In-place initializers | `normal_`, `uniform_`, `bernoulli_` | `w.normal_(0, 0.02)` |
| Distributions | `torch.distributions.*` | `Normal(mu, sd).rsample()` (reparameterized) |
| Log-density / entropy / KL | `log_prob`, `entropy`, `kl_divergence` | `kl_divergence(q, p).sum()` |

## A.8 Autograd and `torch.func` ([Chapters 4](../chapters/04-autograd-basics.md), [5](../chapters/05-autograd-advanced.md))

| Task | API | Example |
|---|---|---|
| Track gradients | `requires_grad=True`, `requires_grad_()` | `w = torch.randn(3, requires_grad=True)` |
| Backpropagate | `backward` | `loss.backward()` |
| Gradient as a value | `autograd.grad` | `(g,) = torch.autograd.grad(E, pos, create_graph=True)` |
| Keep graph for another pass | `retain_graph=True` | `y.backward(retain_graph=True)` |
| Disable tracking | `no_grad`, `inference_mode` | `with torch.inference_mode(): m(x)` |
| Cut the graph | `detach` | `target = target.detach()` |
| Non-leaf gradient | `retain_grad` | `h.retain_grad()` |
| Tensor hook | `register_hook` | `h.register_hook(lambda g: print(g.norm()))` |
| Custom backward | `autograd.Function` | `class F(torch.autograd.Function): ...` |
| Check gradients | `autograd.gradcheck` | `gradcheck(f, (x.double().requires_grad_(),))` |
| Find NaN sources | `autograd.detect_anomaly` | `with torch.autograd.detect_anomaly(): ...` |
| Functional gradient | `func.grad`, `grad_and_value` | `torch.func.grad(f)(x)` |
| Jacobian / Hessian | `func.jacrev`, `jacfwd`, `hessian` | `torch.func.hessian(f)(x)` |
| JVP / VJP | `func.jvp`, `func.vjp` | `out, tangent = torch.func.jvp(f, (x,), (v,))` |
| Vectorize | `func.vmap` | `torch.func.vmap(f, in_dims=(0, None))(xs, w)` |
| Run module with given params | `func.functional_call` | `functional_call(m, params, (x,))` |
| Stack identical models | `func.stack_module_state` | `params, bufs = stack_module_state(models)` |
| Gradient checkpointing | `utils.checkpoint.checkpoint` | `checkpoint(block, x, use_reentrant=False)` |

## A.9 `nn.Module` essentials ([Chapter 7](../chapters/07-nn-module.md))

| Task | API | Example |
|---|---|---|
| Define a module | subclass + `super().__init__()` | `class Net(nn.Module): ...` |
| Parameters / named | `parameters`, `named_parameters` | `sum(p.numel() for p in m.parameters())` |
| Submodules | `children`, `modules`, `named_modules` | `[n for n, _ in m.named_modules()]` |
| Containers | `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList` | `nn.ModuleList([nn.Linear(4, 4)] * 2)` |
| Non-trainable state | `register_buffer` | `self.register_buffer("mean", torch.zeros(d))` |
| Save / load weights | `state_dict`, `load_state_dict` | `m.load_state_dict(torch.load(p))` |
| Train / eval mode | `train()`, `eval()` | `m.eval()` |
| Device / dtype | `.to()` | `m.to(device)` |
| Freeze | `requires_grad_(False)` | `m.encoder.requires_grad_(False)` |
| Initialize | `apply`, `nn.init.*` | `m.apply(lambda l: nn.init.zeros_(l.bias) if isinstance(l, nn.Linear) else None)` |
| Forward hooks | `register_forward_hook`, `register_forward_pre_hook` | `m.fc.register_forward_hook(fn)` |
| Backward hook | `register_full_backward_hook` | `m.fc.register_full_backward_hook(fn)` |
| Parametrizations | `nn.utils.parametrize`, `nn.utils.parametrizations.*` | `parametrizations.weight_norm(m.fc)` |
| Infer input size | `nn.LazyLinear`, `LazyConv2d` | `nn.LazyLinear(10)` |

## A.10 Layers ([Chapters 11](../chapters/11-init-norm-regularization.md), [13](../chapters/13-cnns.md)–[15](../chapters/15-attention-transformers.md))

| Layer | Input → output shape | Example |
|---|---|---|
| `nn.Linear(in, out)` | `(*, in)` → `(*, out)` | `nn.Linear(128, 10)` |
| `nn.Bilinear(in1, in2, out)` | `(*, in1), (*, in2)` → `(*, out)` | `nn.Bilinear(8, 8, 4)` |
| `nn.Conv1d/2d/3d(Cin, Cout, k, stride, padding, dilation, groups)` | `(B, Cin, H, W)` → `(B, Cout, H', W')` | `nn.Conv2d(3, 64, 3, padding=1)` |
| `nn.ConvTranspose2d` | upsampling | `nn.ConvTranspose2d(64, 32, 2, stride=2)` |
| `nn.MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d` | spatial reduction | `nn.AdaptiveAvgPool2d(1)` |
| `nn.Upsample`, `F.interpolate` | resize | `F.interpolate(x, scale_factor=2, mode="bilinear")` |
| `nn.BatchNorm1d/2d(C)` | normalize over batch (+ spatial) | `nn.BatchNorm2d(64)` |
| `nn.LayerNorm(shape)`, `nn.RMSNorm(shape)` | normalize trailing dims per example | `nn.LayerNorm(512)` |
| `nn.GroupNorm(G, C)` | normalize channel groups per example | `nn.GroupNorm(8, 64)` |
| `nn.Dropout(p)`, `Dropout2d` | random zeroing (train mode only) | `nn.Dropout(0.1)` |
| `nn.Embedding(V, d)` | `(*)` int64 → `(*, d)` | `nn.Embedding(50000, 768)` |
| `nn.RNN/LSTM/GRU(in, hidden, num_layers, batch_first)` | `(B, T, in)` → `(B, T, H)`, `(h, c)` | `nn.LSTM(32, 64, batch_first=True)` |
| `nn.MultiheadAttention(E, heads, batch_first)` | `(B, T, E)` ×3 → `(B, T, E)` | `nn.MultiheadAttention(256, 8, batch_first=True)` |
| `F.scaled_dot_product_attention(q, k, v)` | `(B, h, T, d)` → `(B, h, T, d)` | `F.scaled_dot_product_attention(q, k, v, is_causal=True)` |
| `nn.TransformerEncoderLayer(d, h, ff, batch_first, norm_first)` | `(B, T, d)` → `(B, T, d)` | `nn.TransformerEncoderLayer(256, 8, 1024, batch_first=True)` |
| Activations | `ReLU`, `GELU`, `SiLU`, `Tanh`, `Softplus`, `LeakyReLU` | `nn.SiLU()` (smooth: potentials) |
| Shape helpers | `nn.Flatten`, `nn.Unflatten`, `nn.Identity` | `nn.Flatten(1)` |

Output size of a convolution or pooling layer: $H_{out}=\lfloor(H+2p-d(k-1)-1)/s\rfloor+1$.

## A.11 Losses ([Chapter 8](../chapters/08-losses-optimizers.md))

| Loss | Input / target | Example |
|---|---|---|
| `nn.MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss` | same shapes | `F.mse_loss(pred, y)` |
| `nn.CrossEntropyLoss` | logits `(B, C)`; int64 `(B,)` or probs `(B, C)` | `F.cross_entropy(logits, y, label_smoothing=0.1)` |
| `nn.NLLLoss` | log-probabilities, int64 targets | `F.nll_loss(logp, y)` |
| `nn.BCEWithLogitsLoss` | logits and float targets, same shape | `F.binary_cross_entropy_with_logits(z, y, pos_weight=w)` |
| `nn.GaussianNLLLoss` | mean, target, variance | `nn.GaussianNLLLoss()(mu, y, var)` |
| `nn.KLDivLoss` | log-probs input, probs target | `F.kl_div(logq, p, reduction="batchmean")` |
| `nn.PoissonNLLLoss` | log-rate (default), counts | `nn.PoissonNLLLoss()(log_rate, k)` |
| `nn.CosineEmbeddingLoss`, `TripletMarginLoss`, `MarginRankingLoss` | pairs / triplets | `nn.TripletMarginLoss(margin=1.0)(a, p, n)` |
| `nn.CTCLoss` | log-probs `(T, B, C)`, targets, lengths | sequence labelling |
| Common arguments | `reduction="mean"/"sum"/"none"`, `ignore_index`, `weight` | `F.cross_entropy(z, y, ignore_index=-100)` |

## A.12 Optimizers, schedules and clipping ([Chapter 8](../chapters/08-losses-optimizers.md))

| Task | API | Example |
|---|---|---|
| SGD (momentum, Nesterov) | `optim.SGD` | `SGD(m.parameters(), lr=0.1, momentum=0.9, nesterov=True)` |
| Adam / AdamW | `optim.Adam`, `optim.AdamW` | `AdamW(m.parameters(), lr=3e-4, weight_decay=0.1)` |
| Others | `RMSprop`, `Adagrad`, `LBFGS`, `NAdam`, `RAdam` | `LBFGS(params, line_search_fn="strong_wolfe")` |
| Parameter groups | list of dicts | `AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}])` |
| Step / clear | `step`, `zero_grad(set_to_none=True)` | `opt.zero_grad(); loss.backward(); opt.step()` |
| Clip gradients | `nn.utils.clip_grad_norm_`, `clip_grad_value_` | `clip_grad_norm_(m.parameters(), 1.0)` |
| Schedules | `lr_scheduler.StepLR`, `CosineAnnealingLR`, `OneCycleLR`, `LinearLR`, `SequentialLR`, `LambdaLR`, `ReduceLROnPlateau` | `OneCycleLR(opt, max_lr=1e-3, total_steps=N)` |
| Order | after `opt.step()` | `opt.step(); sched.step()` |
| Weight averaging | `optim.swa_utils.AveragedModel`, `SWALR`, `update_bn` | `ema = AveragedModel(m, multi_avg_fn=get_ema_multi_avg_fn(0.999))` |
| Save / restore | `opt.state_dict()`, `load_state_dict` | `ck = {"model": m.state_dict(), "opt": opt.state_dict()}` |

## A.13 Data loading ([Chapter 9](../chapters/09-data-pipelines.md))

| Task | API | Example |
|---|---|---|
| Map-style dataset | subclass `Dataset` (`__len__`, `__getitem__`) | `TensorDataset(X, Y)` |
| Streaming dataset | subclass `IterableDataset` | procedural data (Capstone 7) |
| Batching | `DataLoader(ds, batch_size, shuffle, drop_last)` | `DataLoader(ds, 64, shuffle=True)` |
| Workers / pinning | `num_workers`, `pin_memory`, `persistent_workers` | `DataLoader(ds, 64, num_workers=4, pin_memory=True)` |
| Custom batching | `collate_fn` | padding or graph batching |
| Samplers | `RandomSampler`, `WeightedRandomSampler`, `DistributedSampler` | `WeightedRandomSampler(w, len(w))` |
| Reproducible order | `generator=`, `worker_init_fn=` | `DataLoader(ds, generator=g, worker_init_fn=seed_worker)` |
| Split | `random_split`, `Subset` | `random_split(ds, [0.8, 0.2], generator=g)` |
| Padding | `nn.utils.rnn.pad_sequence`, `pack_padded_sequence` | `pad_sequence(seqs, batch_first=True)` |

## A.14 Saving, exporting and deploying ([Chapter 26](../chapters/26-deployment.md))

| Task | API | Example |
|---|---|---|
| Save / load tensors and dicts | `torch.save`, `torch.load(weights_only=True)` | `torch.save({"model": m.state_dict()}, "ck.pt")` |
| Map to CPU when loading | `map_location` | `torch.load(p, map_location="cpu")` |
| Export a graph | `torch.export.export`, `Dim` | `export(m, (x,), dynamic_shapes=({0: Dim("b")},))` |
| Save / load exported program | `torch.export.save`, `torch.export.load` | `torch.export.load(p).module()` |
| ONNX | `torch.onnx.export` | needs the `onnx` package |
| Inference mode | `inference_mode` | `with torch.inference_mode(): m(x)` |
| Pruning | `nn.utils.prune` | `prune.l1_unstructured(m.fc, "weight", 0.5)` |
| Quantization | `torchao` / PT2E flows | weight-only int8, dynamic int8 |

## A.15 Performance and profiling ([Chapters 12](../chapters/12-debugging-profiling.md), [23](../chapters/23-performance.md))

| Task | API | Example |
|---|---|---|
| Compile | `torch.compile` | `m = torch.compile(m, mode="max-autotune")` |
| Mixed precision | `autocast`, `amp.GradScaler` | `scaler.scale(loss).backward(); scaler.step(opt); scaler.update()` |
| Threads (CPU) | `set_num_threads` | `torch.set_num_threads(4)` |
| Benchmark | `torch.utils.benchmark.Timer` | `Timer("f()", globals={"f": f}).blocked_autorange()` |
| Profile | `torch.profiler.profile` | `prof.key_averages().table(sort_by="self_cpu_time_total")` |
| FLOPs | `utils.flop_counter.FlopCounterMode` | `with FlopCounterMode(display=False) as c: f()` |
| GPU memory | `cuda.max_memory_allocated`, `cuda.empty_cache` | `torch.cuda.max_memory_allocated() / 2**30` |
| GPU sync | `cuda.synchronize` | before reading a timer |
| Channels-last | `memory_format=torch.channels_last` | `m.to(memory_format=torch.channels_last)` |

## A.16 Distributed ([Chapter 24](../chapters/24-distributed-training.md))

| Task | API | Example |
|---|---|---|
| Initialize | `dist.init_process_group` | `dist.init_process_group("nccl")` (`"gloo"` on CPU) |
| Identity | `get_rank`, `get_world_size` | `rank = dist.get_rank()` |
| Collectives | `all_reduce`, `broadcast`, `all_gather`, `reduce_scatter`, `barrier` | `dist.all_reduce(t, op=dist.ReduceOp.SUM)` |
| Data parallel | `nn.parallel.DistributedDataParallel` | `DDP(m, device_ids=[local_rank])` |
| Skip sync while accumulating | `no_sync` | `with ddp.no_sync(): loss.backward()` |
| Sharded | `torch.distributed.fsdp.fully_shard` | `fully_shard(block)` for each block, then the model |
| Launch | `torchrun` | `torchrun --nproc_per_node=4 train.py` |

---

## A.17 Cookbook checks

The rows most often misremembered, verified in code.

```python
import torch
torch.set_num_threads(1)
x = torch.arange(24).reshape(2, 3, 4)
print("permute:", tuple(x.permute(2, 0, 1).shape), "| transpose(0, 2):", tuple(x.transpose(0, 2).shape))
print("flatten(1):", tuple(x.flatten(1).shape), "| unflatten:", tuple(x.flatten(1).unflatten(1, (3, 4)).shape))
print("unsqueeze(1):", tuple(x.unsqueeze(1).shape), "| x[:, None]:", tuple(x[:, None].shape))
print("stack:", tuple(torch.stack([x, x]).shape), "| cat dim 0:", tuple(torch.cat([x, x]).shape))
print("expand shares memory:", torch.ones(3, 1).expand(3, 4).stride(), "| repeat copies:",
      torch.ones(3, 1).repeat(1, 4).stride())
print("view of transpose is contiguous?", x.transpose(1, 2).is_contiguous())
print("broadcast (3,1)+(4,):", tuple((torch.ones(3, 1) + torch.ones(4)).shape))
print("chunk:", [tuple(t.shape) for t in torch.randn(2, 12).chunk(3, dim=-1)])
```

**What you should see:** `permute: (4, 2, 3)`, `transpose(0, 2): (4, 3, 2)`, `flatten(1): (2, 12)`, `unflatten: (2, 3, 4)`, `unsqueeze(1)` and `x[:, None]` both `(2, 1, 3, 4)`, `stack: (2, 2, 3, 4)` vs `cat dim 0: (4, 3, 4)`, strides `(1, 0)` for `expand` (stride 0: no copy) vs `(4, 1)` for `repeat`, `False` for the contiguity of a transpose, `(3, 4)` for the broadcast and three `(2, 4)` chunks.

```python
import torch
torch.set_num_threads(1)
logp = torch.log_softmax(torch.tensor([[2.0, 0.5, 0.1], [0.2, 0.3, 3.0]]), -1)
y = torch.tensor([0, 2])
print("gather (log-prob of the true class):", logp.gather(1, y[:, None]).squeeze(1).tolist())
print("one-hot via scatter:", torch.zeros(2, 3).scatter_(1, y[:, None], 1.0).tolist())
dst = torch.tensor([0, 0, 2, 1]); msg = torch.tensor([1.0, 2.0, 3.0, 4.0])
print("index_add_ (sum per node):", torch.zeros(3).index_add_(0, dst, msg).tolist())
x = torch.tensor([-1.0, 0.5, 2.0])
print("where:", torch.where(x > 0, x, 0.0).tolist(), "| masked_fill:", x.masked_fill(x < 0, 0.0).tolist())
print("topk:", torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0]).topk(2).values.tolist(),
      "| kthvalue(k=2):", torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0]).kthvalue(2).values.item())
print("einsum trace / batched matmul:", torch.einsum("ii->", torch.eye(3)).item(),
      tuple(torch.einsum("bij,bjk->bik", torch.randn(5, 2, 3), torch.randn(5, 3, 4)).shape))
print("var biased vs unbiased:", torch.tensor([1.0, 2.0, 3.0, 4.0]).var(unbiased=False).item(),
      torch.tensor([1.0, 2.0, 3.0, 4.0]).var().item())
```

**What you should see:** the true-class log-probabilities `[-0.317, -0.120]` (to three decimals), the one-hot rows `[[1, 0, 0], [0, 0, 1]]`, the per-node sums `[3.0, 4.0, 3.0]` (messages 1 and 2 go to node 0, 4 to node 1, 3 to node 2), `[0.0, 0.5, 2.0]` from both `where` and `masked_fill`, `topk` values `[5.0, 4.0]` and `kthvalue(k=2)` equal to 1.0 (the second smallest, here a tie), trace 3.0 and batched-matmul shape `(5, 2, 4)`, and variances 1.25 (biased) vs 1.667 (unbiased).

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
x = torch.randn(64, 4)
y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()          # a learnable 3-class rule
model.train()
for step in range(100):                                  # the canonical training step
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
model.eval()
with torch.inference_mode():
    acc = (model(x).argmax(1) == y).float().mean().item()
print(f"final loss {loss.item():.3f}, train accuracy {acc:.2f}, final lr {sched.get_last_lr()[0]:.2e}")
print("parameters:", sum(p.numel() for p in model.parameters()),
      "| state_dict keys:", list(model.state_dict().keys()))
```

**What you should see:** a final loss of about 0.27 and training accuracy of about 0.95 on the learnable rule, a final learning rate of 0 (the cosine schedule ends at `eta_min=0` after `T_max` steps), 131 parameters and the four `state_dict` keys `0.weight`, `0.bias`, `2.weight`, `2.bias` (the ReLU at index 1 has no parameters).
