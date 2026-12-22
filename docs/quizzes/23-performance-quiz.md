# Chapter 23 quiz — Performance

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 23](../chapters/23-performance.md), grouped by concept. *Single* questions have exactly one correct option; *multiple — select all that apply* questions have one or more. Commit to an answer before opening the explanation, which discusses every option. Numerical facts quoted in the answers were checked by running PyTorch 2.x on a CPU; timing statements are about directions and orders of magnitude, since absolute times depend on the machine.

## Part A — Where the time goes (Q1–Q12)

**Q1 (single).** A model made of hundreds of tiny tensor operations runs at the same speed when you double every tensor's size. The model is

- (A) compute-bound
- (B) memory-bandwidth-bound
- (C) overhead-bound (Python and dispatch dominate)
- (D) I/O-bound

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** If the work per op doubles and the time does not change, the time is not spent on the work but on the fixed per-op cost.

- (A) A compute-bound model would slow down about 2× (or more for matmuls).
- (B) A bandwidth-bound model would slow down about 2× (twice the bytes).
- (D) Nothing indicates file or network I/O.

</details>

**Q2 (single).** What is the arithmetic intensity (FLOP/byte) of `y = x + 1` in fp32, counting one read and one write per element?

- (A) 0.125
- (B) 0.25
- (C) 1
- (D) 8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** One FLOP per element, 8 bytes moved (4 read + 4 written): $1/8$.

- (B) counts only 4 bytes.
- (C) counts elements, not bytes.
- (D) is the inverse.

</details>

**Q3 (single).** For a square matmul $C=AB$ of size $n$ in fp32, the FLOP count is

- (A) $n^2$
- (B) $n^3$
- (C) $2n^3$
- (D) $3n^2$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $n^2$ outputs, each a dot product of length $n$: $n$ multiplies and $n$ adds.

- (A) is the number of outputs.
- (B) counts only multiplications.
- (D) is the number of elements read and written.

</details>

**Q4 (multiple — select all that apply).** Which operations are typically memory-bandwidth-bound on a GPU?

- (A) `torch.relu(x)` on a large tensor
- (B) LayerNorm
- (C) A $8192\times8192$ matmul in bf16
- (D) Adding a bias to activations
- (E) A $(1, 4096)\times(4096,4096)$ matrix-vector product

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D) Elementwise or reduction ops with intensity of order 1.
- (C) Large matmul: intensity of thousands of FLOP/byte, compute-bound.
- (E) Batch 1: intensity about 1 FLOP/byte in bf16 — it reads the whole weight matrix for $2d^2$ FLOPs (Exercise 23.1).

</details>

**Q5 (single).** In the roofline model, achievable throughput is

- (A) peak FLOP/s always
- (B) $\min(\text{peak FLOP/s},\ I\times\text{bandwidth})$
- (C) $\max(\text{peak FLOP/s},\ I\times\text{bandwidth})$
- (D) bandwidth / intensity

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Below the ridge point the memory system limits you; above it, the arithmetic units do.

- (A) ignores memory limits.
- (C) would allow exceeding the hardware peak.
- (D) has the wrong units (bytes²/s/FLOP).

</details>

**Q6 (single).** The intensity of an $n\times n$ fp32 matmul (counting reading $A$, $B$ and writing $C$ once) for $n=512$ is about

- (A) 0.125
- (B) 8.5
- (C) 85
- (D) 512

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $2n^3/(12n^2)=n/6\approx85.3$, the value printed in section 23.1.

- (A) is the elementwise add.
- (B) is ten times too small.
- (D) would be $n$ itself.

</details>

**Q7 (multiple — select all that apply).** Which remedies target the *overhead-bound* regime?

- (A) Batching many small operations into one larger one
- (B) `torch.compile` fusion
- (C) CUDA graphs (`mode="reduce-overhead"`)
- (D) Switching matmuls from fp32 to TF32
- (E) Vectorizing Python loops

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) all reduce the number of Python-level calls or kernel launches.
- (D) speeds up compute-bound matmuls; it does nothing for launch overhead.

</details>

**Q8 (single).** Why does fusing a chain of six elementwise ops into one kernel speed it up even though the FLOP count is unchanged?

- (A) The fused kernel uses fewer FLOPs.
- (B) The chain is memory-bound: fusion reads the input once and writes the output once instead of materializing every intermediate.
- (C) Fusion uses the tensor cores.
- (D) Fusion converts the computation to fp16.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 23.5.5 measured about 2.9× for exactly this reason.

- (A) The FLOPs are the same.
- (C) Elementwise ops don't use tensor cores.
- (D) Inductor keeps the dtype.

</details>

**Q9 (multiple — select all that apply).** Which layers does a PyTorch op call pass through before the kernel runs?

- (A) The Python interpreter
- (B) The dispatcher selecting an implementation by dispatch keys (device, dtype, autograd, autocast...)
- (C) Autograd recording a graph node when gradients are required
- (D) A mandatory JIT compilation of the op
- (E) The CUDA driver, for GPU tensors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True; each adds overhead.
- (D) Eager ops call precompiled kernels; JIT compilation happens only with `torch.compile` (or TorchScript).

</details>

**Q10 (single).** A large matmul runs at 70% of peak, but the whole transformer runs at 40%. The most likely reason is

- (A) the matmul is slow
- (B) time spent in memory-bound ops (normalization, activations, softmax, residual adds) and overhead between matmuls
- (C) a wrong `dtype`
- (D) the data loader

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** This is the gap compilers and fused kernels (e.g. FlashAttention) attack.

- (A) The matmul itself is efficient.
- (C) Nothing suggests a dtype problem.
- (D) Possible in general, but the stated symptom is the classic matmul-versus-rest gap.

</details>

**Q11 (single).** Doubling the batch of a matrix-vector-dominated inference workload (batch 1 → 2) roughly

- (A) doubles the time
- (B) leaves the time almost unchanged, because the weights are read once for both rows
- (C) halves the time
- (D) quadruples the time

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** At batch 1 the cost is dominated by reading the weight matrix; a second row reuses it, so throughput nearly doubles.

- (A) would hold for a compute-bound op.
- (C) and (D) have no basis.

</details>

**Q12 (multiple — select all that apply).** Which statements about the "6N rule" for training FLOPs are true?

- (A) Forward costs about $2N$ FLOPs per token for a dense network with $N$ parameters.
- (B) Backward costs about $4N$: $2N$ for input gradients and $2N$ for weight gradients.
- (C) The first layer's input gradient is skipped when the input does not require grad.
- (D) It counts elementwise ops exactly.
- (E) For the chapter's 100→200→10 MLP with batch 32, `FlopCounterMode` gave exactly $6NB$ when the input required grad.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) True.
- (D) It ignores elementwise work (activations, biases, norms).
- (E) True: 4,224,000 FLOPs; 2,944,000 when the input did not require grad.

</details>

## Part B — Benchmarking and threads (Q13–Q24)

**Q13 (multiple — select all that apply).** Which one-time costs can make the first call of a function slower than later calls?

- (A) Memory allocation (the caching allocator has not yet reserved blocks)
- (B) Kernel selection or autotuning (e.g. cuDNN benchmark mode)
- (C) `torch.compile` tracing and code generation
- (D) The number of FLOPs of the operation
- (E) Lazy initialization of libraries and CUDA context

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.** In section 23.2 the naive single call was about 20× slower than the steady-state median.

- (A), (B), (C), (E) are one-time costs that warm-up excludes.
- (D) The FLOP count is the same on every call.

</details>

**Q14 (single).** You time a CUDA matmul with `t0 = time.perf_counter(); y = a @ a; print(time.perf_counter() - t0)` and get 20 microseconds for a huge matrix. What happened?

- (A) The GPU is extremely fast.
- (B) You measured the kernel *launch*; the kernel runs asynchronously. Synchronize before reading the clock, or use CUDA events.
- (C) The matmul was cached.
- (D) `perf_counter` has microsecond resolution only.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No GPU does a large matmul in 20 µs.
- (C) PyTorch does not cache results.
- (D) Resolution is not the issue.

</details>

**Q15 (multiple — select all that apply).** What does `torch.utils.benchmark.Timer` do for you?

- (A) Warm-up
- (B) Setting the number of threads (`num_threads`)
- (C) CUDA synchronization
- (D) Choosing the number of repetitions with `blocked_autorange`
- (E) Making the code run faster

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) True.
- (E) It measures; it doesn't optimize.

</details>

**Q16 (single).** Which statistic does `Measurement.median` report?

- (A) The fastest run
- (B) The median time per run across measured blocks
- (C) The total time
- (D) The first run

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Robust to occasional slow outliers; `iqr` gives the spread.

- (A) would be the minimum.
- (C) and (D) are not what it returns.

</details>

**Q17 (multiple — select all that apply).** Which are benchmarking mistakes?

- (A) Benchmarking with `requires_grad=True` inputs when production runs under `inference_mode`
- (B) Comparing two variants in one process where the second benefits from the first's warm-up
- (C) Reporting the median of many runs and the hardware
- (D) Benchmarking $1024\times1024$ when production uses $1000\times1000$
- (E) Calling `.item()` inside the timed loop when production does not

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) all measure something other than what you will run.
- (C) is good practice.

</details>

**Q18 (single).** In the chapter's `Compare` table, `float64` matmuls took about

- (A) the same time as `float32`
- (B) about twice as long as `float32`
- (C) ten times as long
- (D) half as long

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** For example 2350 µs vs 5000 µs at $n=256$: twice the bytes and half the SIMD width.

- (A), (C), (D) don't match the measurement or the reasoning. (On many GPUs the fp64 penalty is much larger than 2×.)

</details>

**Q19 (single).** What is "oversubscription" on a CPU?

- (A) Using more RAM than available
- (B) Running more threads than cores, e.g. several processes each using all cores, so threads compete for cores and caches
- (C) Allocating too many tensors
- (D) Using too many GPUs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter's busy machine showed 2 threads *slower* than 1.

- (A), (C), (D) are different problems.

</details>

**Q20 (multiple — select all that apply).** Which settings control CPU threading in PyTorch?

- (A) `torch.set_num_threads`
- (B) `OMP_NUM_THREADS` environment variable at startup
- (C) `torch.set_num_interop_threads`, set once before parallel work
- (D) `torch.backends.cudnn.benchmark`
- (E) `DataLoader(num_workers=...)`, which adds processes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) control threads; (E) adds worker processes that also consume cores.
- (D) is a cuDNN autotuning flag for GPU convolutions.

</details>

**Q21 (single).** For a $64\times64$ matmul, using more intra-op threads typically

- (A) gives a linear speed-up
- (B) helps little or hurts, because thread coordination overhead is comparable to the work
- (C) is impossible
- (D) changes the result

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Linear speed-ups need enough work per thread.
- (C) It is possible, just not useful.
- (D) Threading may change summation order slightly, but that is not the main effect asked about.

</details>

**Q22 (single).** Why does `torchrun` set `OMP_NUM_THREADS=1` by default for multi-process jobs?

- (A) To disable OpenMP
- (B) To avoid oversubscription when several processes share a node
- (C) Because GPUs need it
- (D) To make results deterministic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Each process would otherwise start one thread per core.

- (A) OpenMP is still used, with one thread.
- (C) GPU kernels don't use OpenMP threads.
- (D) Determinism is not the purpose.

</details>

**Q23 (multiple — select all that apply).** A device-agnostic timing helper should:

- (A) Call `torch.cuda.synchronize()` on CUDA before reading the clock
- (B) Call `torch.mps.synchronize()` on MPS
- (C) Do nothing extra on CPU
- (D) Always call `torch.cuda.synchronize()`, even on a CPU-only machine
- (E) Report a robust statistic over repetitions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) as in section 23.2.3.
- (D) would fail or be meaningless without CUDA.

</details>

**Q24 (multiple — select all that apply).** Compared with `torch.utils.benchmark`, Python's `timeit` module:

- (A) does not synchronize CUDA
- (B) disables garbage collection during timing by default
- (C) does not set PyTorch's thread count
- (D) synchronizes CUDA automatically
- (E) can still be used correctly if you add synchronization and warm-up yourself

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) are the differences listed in the chapter.
- (D) False: that's what `torch.utils.benchmark` adds.
- (E) True: the rules matter, not the tool.

</details>

## Part C — Eager-mode efficiency (Q25–Q36)

**Q25 (single).** Computing all pairwise distances of 300 points with a double Python loop versus broadcasting was, in the chapter's measurement, slower by roughly

- (A) 2×
- (B) 10×
- (C) several hundred times
- (D) no difference

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** 8358 ms versus 10.6 ms: about 800× (and about 8000× versus the Gram trick).

- (A), (B), (D) underestimate the per-op Python overhead of 90,000 iterations.

</details>

**Q26 (single).** Why did the Gram-matrix trick $\|x\|^2+\|y\|^2-2x\cdot y$ give a larger error than broadcasting?

- (A) It uses fp16.
- (B) Catastrophic cancellation when the two points are close: two large nearly equal numbers are subtracted.
- (C) It forgets the square root.
- (D) Matmuls are inaccurate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter measured a maximum difference of 1.4e-3.

- (A) Everything is fp32.
- (C) The code takes the square root.
- (D) The matmul is accurate; the subtraction loses digits.

</details>

**Q27 (multiple — select all that apply).** On a GPU, which of these force a host–device synchronization?

- (A) `loss.item()`
- (B) `print(tensor)`
- (C) `x[x > 0]` (boolean-mask indexing)
- (D) `torch.where(x > 0, x, 0)`
- (E) `if x.sum() > 0:`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (E) read values on the host.
- (C) has a data-dependent output size, which the host must know to allocate.
- (D) has a static output shape and stays on the device.

</details>

**Q28 (single).** Which logging pattern avoids a synchronization every step?

- (A) `running += loss.item()`
- (B) `running += loss.detach()` and `running.item()` every $k$ steps
- (C) `running += loss` (without detach)
- (D) `print(loss)` every step

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) syncs each step.
- (C) keeps every step's autograd graph alive — a memory leak.
- (D) syncs and prints each step.

</details>

**Q29 (multiple — select all that apply).** About optimizer implementations:

- (A) `foreach=True` uses multi-tensor kernels over lists of parameters.
- (B) `fused=True` performs the whole update in a single fused kernel where supported.
- (C) The three implementations give identical updates up to floating-point reassociation.
- (D) `foreach` changes the optimization algorithm.
- (E) In the chapter, `fused` Adam was the fastest of the three on CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) True (fused differed by at most 1.5e-8).
- (D) False: same algorithm.
- (E) True: 13 ms versus 39 ms (foreach) and 62 ms (loop) in our measurement.

</details>

**Q30 (single).** You benchmark an optimizer on a `copy.deepcopy(model)` whose original parameters had `.grad` set, and the step takes microseconds. Why?

- (A) The optimizer is fused.
- (B) `deepcopy` does not copy `.grad`, so all gradients are `None` and the optimizer skips every parameter.
- (C) The model is too small.
- (D) The learning rate is 0.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A trap the chapter's code explicitly avoids.

- (A), (C), (D) don't explain a no-op step.

</details>

**Q31 (multiple — select all that apply).** Compare `torch.no_grad()` and `torch.inference_mode()`:

- (A) Both disable graph recording.
- (B) `inference_mode` also skips version-counter and view tracking.
- (C) Tensors created under `inference_mode` cannot later be used in autograd-recorded computations.
- (D) `inference_mode` switches dropout off.
- (E) Outputs created under `inference_mode` report `is_inference() == True`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) False: dropout and batch-norm behaviour is controlled by `model.eval()`.

</details>

**Q32 (multiple — select all that apply).** What does `model.eval()` do?

- (A) Switches dropout layers to identity
- (B) Makes batch norm use running statistics instead of batch statistics
- (C) Disables gradient tracking
- (D) Sets `model.training = False` recursively on all submodules
- (E) Converts the model to fp16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True: it changes *behaviour*.
- (C) False: use `no_grad`/`inference_mode`.
- (E) False: no dtype change.

</details>

**Q33 (single).** Why can padding a vocabulary size from 50257 to 50304 speed up a GPT model on GPUs?

- (A) It reduces the number of parameters.
- (B) 50304 is a multiple of 64, which maps the output matmul efficiently onto tensor-core tiles.
- (C) It improves accuracy.
- (D) It removes the softmax.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It adds parameters.
- (C), (D) Not the reason.

</details>

**Q34 (multiple — select all that apply).** Which statements about memory layout are correct?

- (A) `x.t()` is a view with swapped strides; no data are copied.
- (B) `x.t().contiguous()` copies the data.
- (C) Many kernels silently call `.contiguous()` on non-contiguous inputs.
- (D) `channels_last` can speed up convolutions on tensor-core GPUs.
- (E) A transposed view is always slower to read than a copy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) True; in Exercise 23.9 `.contiguous()` was the most expensive line.
- (E) False: reductions on the transposed view were about as fast as on the original.

</details>

**Q35 (single).** In Worked example 23.1, which single change gave the largest speed-up?

- (A) Deferring `.item()`
- (B) Foreach Adam
- (C) Replacing the per-sample Python loss loop by one `mse_loss`
- (D) Changing the learning rate

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** 29.6 ms → 5.4 ms per step.

- (A), (B) together gave the further step to 4.8 ms.
- (D) does not affect speed.

</details>

**Q36 (single).** Why must an optimization like those in Worked example 23.1 leave the final loss unchanged (here 1.1021 in all versions)?

- (A) It doesn't matter.
- (B) A speed optimization that changes results (beyond deliberate precision changes) is a bug; identical results are a cheap correctness test.
- (C) Because PyTorch is deterministic on all hardware.
- (D) Because the learning rate is small.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Correctness always matters.
- (C) Not true in general (e.g. atomics on GPU).
- (D) Irrelevant.

</details>

## Part D — `torch.compile` (Q37–Q52)

**Q37 (single).** What does TorchDynamo do?

- (A) Generates Triton kernels.
- (B) Symbolically executes Python bytecode (via PEP 523 frame evaluation) to capture tensor operations into FX graphs, with guards.
- (C) Computes gradients ahead of time.
- (D) Converts models to ONNX.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) is Inductor.
- (C) is AOTAutograd.
- (D) is a different export path.

</details>

**Q38 (multiple — select all that apply).** Which are components of the `torch.compile` stack?

- (A) TorchDynamo
- (B) AOTAutograd
- (C) TorchInductor
- (D) TorchScript
- (E) FX graphs as the intermediate representation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) TorchScript is the older, separate compilation path (legacy).

</details>

**Q39 (single).** In the chapter's custom backend example, what happened to the Python `for _ in range(2)` loop?

- (A) It caused a graph break.
- (B) It was unrolled at trace time; the graph contains the two iterations' ops.
- (C) It became a `while` node in the graph.
- (D) It was ignored, changing the result.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The printed code shows `mul`, `y_1`, `mul_1`, `y_2`.

- (A) Loops over constants are traced through.
- (C) FX graphs here are straight-line.
- (D) The compiled result matched eager.

</details>

**Q40 (multiple — select all that apply).** Which typically cause graph breaks?

- (A) `print(...)` inside the compiled function
- (B) `if x.sum() > 0:` (data-dependent Python branch)
- (C) `.item()` used in Python control flow
- (D) `torch.where(cond, a, b)`
- (E) A call into an unsupported C extension

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) leave the graph.
- (D) is an ordinary tensor op and stays in the graph (the chapter's `clean` function has 0 breaks).

</details>

**Q41 (single).** What does `fullgraph=True` do?

- (A) Compiles faster.
- (B) Raises an error at a graph break instead of silently splitting the graph.
- (C) Enables CUDA graphs.
- (D) Disables guards.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter shows `Unsupported` raised for a `print`.

- (A), (C), (D) are not what it does.

</details>

**Q42 (single).** A compiled function is called with input sizes 3, 4, 5, 6, 7 using the default `dynamic=None`. How many compilations occur?

- (A) 1
- (B) 2
- (C) 5
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Static graph for size 3; the size-4 guard failure marks the dimension dynamic and compiles a shape-polymorphic graph used for all later sizes.

- (A) would require `dynamic=True`.
- (C) is `dynamic=False`.
- (D) The first call always compiles.

</details>

**Q43 (multiple — select all that apply).** About guards:

- (A) They encode conditions under which a captured graph is valid (shapes, dtypes, devices, constants).
- (B) They are checked on every call.
- (C) A failed guard triggers a recompilation (or reuse of another cached graph).
- (D) They make compiled code run slower than eager in all cases.
- (E) A Python float argument that changes can fail a guard.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True (Exercise 23.6).
- (D) Guard checks are cheap relative to the work in most models.

</details>

**Q44 (single).** You pass a learning rate as a Python float that changes every step into a compiled function. Which is the safest fix against recompilation?

- (A) Increase the recompile limit.
- (B) Pass it as a tensor.
- (C) Use `fullgraph=True`.
- (D) Use `mode="max-autotune"`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A tensor is a graph input, not a guarded constant.

- (A) treats the symptom.
- (C) changes nothing about guards on scalars.
- (D) makes each compilation more expensive.

</details>

**Q45 (multiple — select all that apply).** What information does `torch._dynamo.explain(fn)(x)` provide?

- (A) The number of graphs captured
- (B) The number of graph breaks
- (C) The reasons for the breaks
- (D) The generated Triton/C++ source
- (E) A predicted speed-up

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) are its outputs (`graph_count`, `graph_break_count`, `break_reasons`).
- (D) Use `TORCH_LOGS=output_code`.
- (E) Not provided; measure instead.

</details>

**Q46 (multiple — select all that apply).** Which `TORCH_LOGS` settings and tools help diagnose compile issues?

- (A) `TORCH_LOGS="graph_breaks"`
- (B) `TORCH_LOGS="recompiles"`
- (C) `TORCH_LOGS="output_code"`
- (D) `TORCH_COMPILE_DEBUG=1`
- (E) `CUDA_VISIBLE_DEVICES=""`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) as listed in section 23.5.4.
- (E) hides GPUs; it is not a compiler diagnostic.

</details>

**Q47 (single).** Compiled results differ from eager. Which debugging ladder isolates the faulty layer?

- (A) Try `backend="eager"`, then `"aot_eager"`, then `"inductor"`; the first backend that shows the discrepancy points to Dynamo, AOTAutograd or Inductor respectively.
- (B) Increase the batch size.
- (C) Use `mode="max-autotune"`.
- (D) Disable autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) don't isolate anything.

</details>

**Q48 (single).** Which mode adds CUDA graphs to reduce launch overhead?

- (A) `"default"`
- (B) `"reduce-overhead"`
- (C) `"max-autotune-no-cudagraphs"`
- (D) `"eager"`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** (`"max-autotune"` also uses CUDA graphs, plus autotuning.)

- (A) does not use CUDA graphs.
- (C) explicitly excludes them.
- (D) is a backend, not a mode, and does no code generation.

</details>

**Q49 (multiple — select all that apply).** What does AOTAutograd contribute?

- (A) Traces the backward pass ahead of time into a joint graph
- (B) Decomposes ops into a smaller primitive set
- (C) Decides which activations to save vs recompute (min-cut rematerialization)
- (D) Captures Python bytecode
- (E) Generates C++ code

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) is Dynamo's job.
- (E) is Inductor's job.

</details>

**Q50 (multiple — select all that apply).** About Inductor's code generation:

- (A) On CPU it generates C++/OpenMP code compiled with the system C++ compiler.
- (B) On GPU it generates Triton kernels.
- (C) It calls vendor libraries for large matmuls and convolutions.
- (D) It needs no C++ compiler on CPU.
- (E) It fuses pointwise and reduction operations.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) False: that's why CPU compilation needs a working toolchain.

</details>

**Q51 (single).** In section 23.5.5, the compiled elementwise chain matched eager to about `1.8e-07`, not bit-for-bit. Why?

- (A) A compiler bug
- (B) Fusion and code generation can change the order and form of floating-point operations (e.g. different `tanh`/`sigmoid` implementations), giving rounding-level differences
- (C) The compiled version uses fp16
- (D) Randomness

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Differences at the rounding level are expected.
- (C) No dtype change.
- (D) The function is deterministic.

</details>

**Q52 (multiple — select all that apply).** Which statements about `torch.compile` gains are realistic?

- (A) Large gains on models dominated by memory-bound elementwise ops and overhead
- (B) Little gain on a model that is one huge matmul
- (C) The first call is slower because it compiles
- (D) Guaranteed speed-ups for every model
- (E) Recompilation costs as much as the first compilation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) Never guaranteed; measure.

</details>

## Part E — Mixed precision (Q53–Q68)

**Q53 (single).** The largest finite fp16 value is

- (A) 255
- (B) 65504
- (C) $3.4\times10^{38}$
- (D) 32767

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `torch.finfo(torch.float16).max`.

- (A), (D) are integer limits.
- (C) is fp32's (and bf16's) maximum.

</details>

**Q54 (single).** bf16 has the same exponent range as fp32 but a mantissa of

- (A) 23 bits
- (B) 10 bits
- (C) 7 bits
- (D) 3 bits

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Hence eps $=2^{-7}=0.0078125$.

- (A) fp32; (B) fp16 and TF32; (D) fp8 E4M3.

</details>

**Q55 (single).** What does `torch.tensor(1 + 1e-3, dtype=torch.bfloat16).item()` print?

- (A) 1.001
- (B) 1.0009765625
- (C) 1.0
- (D) 1.0078125

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The spacing above 1 in bf16 is $2^{-7}$; $10^{-3}$ rounds away.

- (A) is not representable.
- (B) is the fp16 result.
- (D) is the next bf16 number above 1, but $1.001$ is closer to 1.

</details>

**Q56 (multiple — select all that apply).** Which values become `0` or `inf` in fp16 but are fine in bf16?

- (A) $10^{-8}$ (underflows to 0 in fp16)
- (B) 70000 (overflows to `inf` in fp16)
- (C) 0.5
- (D) $10^{-30}$
- (E) $10^{5}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) fp16 gives 0.0, bf16 1.0e-8 (approximately).
- (B) fp16 gives `inf`, bf16 70144.
- (C) is exact in both.
- (D) far below fp16's smallest subnormal, fine in bf16's range.
- (E) above 65504: `inf` in fp16.

</details>

**Q57 (single).** Summing 0.01 ten thousand times sequentially in bf16 gave 4.0 in the chapter. Why?

- (A) bf16 cannot represent 0.01.
- (B) Once the running sum reaches 4, the spacing of bf16 numbers (1/32) is more than twice 0.01, so each addition rounds back to the same value.
- (C) Overflow.
- (D) A bug in PyTorch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Between 4 and 8 the bf16 spacing is $4\times2^{-7}=2^{-5}=0.03125$; adding 0.01 (less than half the spacing) changes nothing.

- (A) bf16 represents an approximation of 0.01; that's not the cause.
- (C) Values are tiny compared with the range.
- (D) It is correct rounding.

</details>

**Q58 (multiple — select all that apply).** Under `torch.autocast("cpu", dtype=torch.bfloat16)`, which outputs did the chapter observe?

- (A) `nn.Linear` output: `torch.bfloat16`
- (B) `x @ x.T` with fp32 inputs: `torch.bfloat16`
- (C) `F.mse_loss`: `torch.float32`
- (D) bf16 tensor + fp32 tensor: `torch.float32`
- (E) Parameters converted to `torch.bfloat16`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) as printed in section 23.6.2.
- (E) False: parameters stay fp32; autocast casts copies on the fly.

</details>

**Q59 (multiple — select all that apply).** Which steps of a mixed-precision training iteration belong inside the `autocast` context?

- (A) The forward pass
- (B) The loss computation
- (C) `loss.backward()`
- (D) `optimizer.step()`
- (E) `scaler.update()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A), (B) True.
- (C) Not needed: backward ops use the dtypes of their forward counterparts.
- (D), (E) Work on fp32 master weights and scaler state, outside autocast.

</details>

**Q60 (single).** Why does fp16 training need loss scaling?

- (A) To prevent the loss from overflowing
- (B) To shift small gradient values into fp16's representable range so they don't flush to zero
- (C) To speed up the backward pass
- (D) To make bf16 work

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Gradients below about $6\times10^{-8}$ vanish in fp16; multiplying the loss by $S$ multiplies every gradient by $S$.

- (A) Scaling makes overflow *more* likely; that's what the backoff handles.
- (C) No speed effect.
- (D) bf16 usually doesn't need it.

</details>

**Q61 (multiple — select all that apply).** Dynamic loss scaling:

- (A) Skips the optimizer step when non-finite gradients are found
- (B) Halves the scale after an overflow
- (C) Grows the scale after `growth_interval` consecutive good steps
- (D) Unscales gradients before the optimizer step
- (E) Requires bf16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) as implemented in section 23.6.3.
- (E) It is designed for fp16; bf16 rarely needs it.

</details>

**Q62 (single).** In the toy scaler (growth interval 3, starting at $2^{20}$, a gradient component of $10^{-2}$), why was step 9 skipped?

- (A) The tiny components underflowed.
- (B) At scale $2^{23}$ the scaled component $10^{-2}\times2^{23}\approx83{,}886$ exceeds 65504 and becomes `inf`.
- (C) The learning rate was too high.
- (D) The scaler always skips every tenth step.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The scale was then halved to $2^{22}$.

- (A) Scaling prevented underflow.
- (C) The learning rate plays no role in the skip.
- (D) There is no such rule.

</details>

**Q63 (single).** With `GradScaler`, you want to clip gradients to norm 1.0. What must you do first?

- (A) Nothing
- (B) `scaler.unscale_(optimizer)`, so that clipping acts on true gradients
- (C) `scaler.update()`
- (D) Divide the loss by the scale

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Otherwise the threshold applies to gradients that are $S$ times too large.

- (A) is the bug.
- (C) belongs after the step.
- (D) would undo the purpose of scaling.

</details>

**Q64 (multiple — select all that apply).** Why keep fp32 master weights in mixed-precision training?

- (A) Small updates $\eta g$ would round to zero against weights of order 1 in 16-bit formats.
- (B) In the chapter, $1000$ updates of $-10^{-4}$ left a bf16 weight (and an fp16 weight) at exactly 1.0.
- (C) fp32 weights halve the memory.
- (D) Optimizer states (Adam moments) also need fp32 range and precision.
- (E) They make autocast unnecessary.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) They double the weight memory relative to 16-bit.
- (E) Autocast still provides the fast low-precision compute.

</details>

**Q65 (single).** `torch.set_float32_matmul_precision("high")` on an Ampere GPU

- (A) forces fp64
- (B) allows fp32 matmuls to use TF32 (or similar) tensor-core math
- (C) disables tensor cores
- (D) affects only convolutions

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (C) `"highest"` keeps strict fp32.
- (D) Convolutions are controlled by `torch.backends.cudnn.allow_tf32`.

</details>

**Q66 (single).** The relative error of bf16-autocast gradients versus fp32 gradients for the chapter's MLP was about

- (A) $10^{-7}$
- (B) $5\times10^{-3}$
- (C) 0.5
- (D) exactly 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** About 5.5e-3 for each weight: harmless for SGD, too large for force fields computed by autograd.

- (A) is fp32-level.
- (C) would break training.
- (D) impossible with rounding.

</details>

**Q67 (multiple — select all that apply).** Which practices are correct for numerically sensitive code inside autocast?

- (A) Cast to fp32 explicitly (`y.float()`) before log-sum-exp, variance or norm computations.
- (B) Use `torch.logsumexp` instead of `log(exp(z).sum())`.
- (C) Call `model.half()` to be safe.
- (D) Check output dtypes when in doubt.
- (E) Rely on CPU autocast running `softmax` in fp32.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) makes things worse (no master weights).
- (E) False: on CPU in this version, `softmax` of a bf16 tensor stayed bf16.

</details>

**Q68 (single).** `torch.log(torch.exp(z).sum())` with `z = [12., 11., 10.]` in fp16 gives

- (A) 12.40625
- (B) `inf`
- (C) `nan`
- (D) 12.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $e^{12}\approx162{,}755>65504$ overflows; the log of `inf` is `inf`.

- (A) is the stable `logsumexp` result.
- (C) would need `inf - inf` or `0/0`.
- (D) is just the maximum.

</details>

## Part F — Memory and activation checkpointing (Q69–Q82)

**Q69 (single).** Model-state memory for fp32 training with Adam is about

- (A) 4 bytes per parameter
- (B) 8 bytes per parameter
- (C) 16 bytes per parameter
- (D) 32 bytes per parameter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Weights 4 + gradients 4 + two Adam moments 8.

- (A) weights only; (B) weights and gradients; (D) double counting.

</details>

**Q70 (single).** Does mixed precision with fp32 master weights reduce model-state memory for Adam?

- (A) Yes, by half
- (B) No: $2+2+4+8=16$ bytes per parameter, the same as fp32; it saves activation memory and compute
- (C) Yes, to 4 bytes per parameter
- (D) It doubles it

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) don't match the accounting.

</details>

**Q71 (multiple — select all that apply).** A 7B-parameter model trained with Adam:

- (A) Needs about 104 GiB of model state
- (B) Fits on one 80 GB GPU with room for activations
- (C) Motivates sharding states across GPUs (FSDP/ZeRO)
- (D) Needs about 13 GiB for bf16 inference weights
- (E) Needs about 6.5 GiB for int8 inference weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D, E.**

- (A), (D), (E) from the chapter's calculator.
- (B) False: 104 GiB > 80 GB before any activation.
- (C) True.

</details>

**Q72 (single).** What does `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` let you do?

- (A) Change the learning rate
- (B) Intercept every tensor saved for backward (to count, offload or compress it)
- (C) Register hooks on parameters' gradients
- (D) Save the model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `save_on_cpu` is built on it.

- (A), (D) Unrelated.
- (C) That's `Tensor.register_hook`.

</details>

**Q73 (single).** How many tensors does `x * torch.sigmoid(x)` save for backward, versus `F.silu(x)`?

- (A) 1 vs 1
- (B) 3 vs 1
- (C) 2 vs 2
- (D) 0 vs 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** 12 MB versus 4 MB for a $1000\times1000$ input: the composite saves both multiplication operands plus the sigmoid output for its own backward.

- (A), (C), (D) don't match the measurement.

</details>

**Q74 (multiple — select all that apply).** Activation checkpointing:

- (A) Saves only the region's inputs during forward
- (B) Re-runs the region's forward during backward
- (C) Gives identical gradients when RNG state is preserved
- (D) Reduces model-state memory (weights, optimizer)
- (E) With segments of $\sqrt L$ layers gives $O(\sqrt L)$ activation memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) False: only activations.

</details>

**Q75 (single).** Why pass `use_reentrant=False` to `checkpoint`?

- (A) It is faster on GPU.
- (B) The non-reentrant implementation supports inputs that don't require grad, keyword arguments, nested structures and `torch.autograd.grad`; the reentrant one is legacy.
- (C) It disables recomputation.
- (D) It is required for CPU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not the reason.
- (C) Recomputation still happens.
- (D) Both run on CPU.

</details>

**Q76 (single).** In section 23.7.3, checkpointing the whole 16-layer network reduced forward-saved activations from 4.00 MiB to

- (A) 2.00 MiB
- (B) 1.38 MiB
- (C) 0.12 MiB (just the input)
- (D) 0 MiB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) is not a measured value.
- (B) is the 4-segment `checkpoint_sequential` result.
- (D) The input must be kept to recompute.

</details>

**Q77 (single).** Why did `checkpoint_sequential(net, 4, x)` save 1.38 MiB rather than about 0.4 MiB?

- (A) A bug
- (B) Its last segment is not checkpointed: 3 boundaries plus the full activations of the last 4 layers
- (C) It checkpoints every layer
- (D) It saves parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $3\times0.125+8\times0.125=1.375$ MiB.

- (A) Documented behaviour.
- (C) Then it would save less.
- (D) Parameters were excluded from the count.

</details>

**Q78 (multiple — select all that apply).** Which are pitfalls of checkpointing?

- (A) Dropout masks differ in recomputation if RNG state is not preserved.
- (B) Side effects inside the region (e.g. batch-norm running-stat updates) happen twice.
- (C) With the reentrant implementation and inputs not requiring grad, parameter gradients inside can silently be `None`.
- (D) It changes the model's predictions in eval mode.
- (E) It costs roughly one extra forward pass.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) are pitfalls; (E) is its cost.
- (D) The forward math is unchanged.

</details>

**Q79 (single).** In the model $M(k)=(L/k-1)a_{\text{in}}+k\,a_{\text{layer}}$, the continuous optimum is

- (A) $k^*=L$
- (B) $k^*=\sqrt{L\,a_{\text{in}}/a_{\text{layer}}}$
- (C) $k^*=1$
- (D) $k^*=L\,a_{\text{layer}}/a_{\text{in}}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Set $dM/dk=-La_{\text{in}}/k^2+a_{\text{layer}}=0$. The chapter's numbers gave 2.83.

- (A), (C) are the extremes (no checkpointing, checkpoint every layer).
- (D) has the wrong form.

</details>

**Q80 (multiple — select all that apply).** About the CUDA caching allocator:

- (A) Freed blocks are kept for reuse rather than returned to the driver.
- (B) `nvidia-smi` shows reserved memory, which can exceed what tensors use.
- (C) `torch.cuda.empty_cache()` fixes out-of-memory errors inside your own process.
- (D) Fragmentation can cause OOM with free memory available; `expandable_segments:True` mitigates it.
- (E) `torch.cuda.max_memory_allocated()` reports peak tensor memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) True.
- (C) False: cached memory is already reusable by your process; `empty_cache` only helps *other* processes.

</details>

**Q81 (single).** `total_loss += loss` (without `.detach()`) in a training loop causes

- (A) faster training
- (B) a memory leak: every step's autograd graph stays alive through `total_loss`
- (C) a graph break
- (D) nothing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) don't describe the effect.

</details>

**Q82 (single).** In PyTorch 2.x, `optimizer.zero_grad()` by default

- (A) fills gradients with zeros
- (B) sets gradients to `None` (`set_to_none=True`), freeing their memory until the next backward
- (C) deletes the parameters
- (D) resets optimizer state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) was the old default.
- (C), (D) Not what it does.

</details>

## Part G — CUDA semantics (Q83–Q92)

**Q83 (single).** When Python executes `y = x @ w` on CUDA tensors, the call returns

- (A) after the kernel finishes
- (B) right after the kernel is enqueued on the current stream
- (C) after the CPU copies the result
- (D) after all streams are synchronized

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Asynchronous execution lets the CPU run ahead.

- (A), (C), (D) describe synchronous behaviour.

</details>

**Q84 (multiple — select all that apply).** A CUDA kernel error is reported at an unrelated later line. Which statements are true?

- (A) Asynchronous execution reports errors at a later synchronization point.
- (B) `CUDA_LAUNCH_BLOCKING=1` makes launches synchronous so the error surfaces at the faulty line.
- (C) Setting `torch.manual_seed(0)` fixes the reporting.
- (D) Running the same code on CPU often gives a clearer error message (e.g. an index error).
- (E) Larger batch sizes help locate it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) True.
- (C) Seeds do not change error reporting.
- (D) True: CPU kernels check indices and fail synchronously.
- (E) No effect.

</details>

**Q85 (multiple — select all that apply).** How do you time GPU work correctly?

- (A) `torch.cuda.synchronize()` before reading the host clock
- (B) CUDA events: `start.record()`, work, `end.record()`, `end.synchronize()`, `start.elapsed_time(end)`
- (C) `time.perf_counter()` alone
- (D) `torch.utils.benchmark.Timer`
- (E) Printing the result inside the timed region

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) synchronize correctly.
- (C) measures launch time.
- (E) synchronizes accidentally and adds printing cost.

</details>

**Q86 (single).** Before a compute stream reads a tensor produced by a copy on another stream, you must

- (A) do nothing; streams are ordered globally
- (B) make the compute stream wait, e.g. `compute.wait_stream(copy_stream)` or an event
- (C) call `empty_cache()`
- (D) pin the tensor again

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Different streams are not ordered with respect to each other.

- (A) Only work within one stream is ordered.
- (C), (D) Irrelevant.

</details>

**Q87 (single).** What does `tensor.record_stream(stream)` do?

- (A) Moves the tensor to the stream's device
- (B) Tells the caching allocator the tensor is used on that stream, so its memory isn't reused before that stream's pending work finishes
- (C) Records a CUDA graph
- (D) Profiles the tensor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Not its purpose.

</details>

**Q88 (multiple — select all that apply).** About pinned memory:

- (A) Page-locked host memory enables truly asynchronous `non_blocking=True` copies to the GPU.
- (B) `DataLoader(pin_memory=True)` pins batches in a background thread.
- (C) Pinning everything is free.
- (D) Copies from pageable memory are effectively synchronous.
- (E) On CPU-only runs, `non_blocking=True` is a no-op.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) True.
- (C) Pinned memory is a limited OS resource; over-pinning slows the machine.

</details>

**Q89 (single).** Which workloads benefit most from CUDA graphs?

- (A) A single huge matmul
- (B) Many small kernels where launch overhead dominates (small-batch inference, RL, small models)
- (C) Data loading
- (D) Models with data-dependent control flow

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Launch overhead is negligible there.
- (C) Not a GPU-kernel problem.
- (D) Such models are hard or impossible to capture in a static graph.

</details>

**Q90 (multiple — select all that apply).** Requirements for capturing a CUDA graph:

- (A) Static shapes
- (B) Static memory addresses (inputs copied into fixed buffers)
- (C) No CPU synchronization inside the captured region
- (D) Warm-up on a side stream before capture
- (E) fp16 tensors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) as in section 23.8.4.
- (E) Any dtype works.

</details>

**Q91 (single).** On a CPU, PyTorch operations execute

- (A) asynchronously on streams
- (B) synchronously on the calling thread (with intra-op parallelism inside each op)
- (C) on a separate process
- (D) only after `synchronize()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) There are no CPU streams in this sense.
- (C), (D) Not true.

</details>

**Q92 (multiple — select all that apply).** Which make code device-agnostic?

- (A) A `device` variable chosen once with `torch.cuda.is_available()`
- (B) `torch.autocast(device.type, dtype=...)`
- (C) Hard-coded `.cuda()` calls
- (D) A `sync(device)` helper for timing
- (E) `.to(device, non_blocking=True)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) all work on CPU and GPU.
- (C) fails on CPU-only machines.

</details>

## Part H — Profiling and the input pipeline (Q93–Q100)

**Q93 (single).** In `prof.key_averages().table(sort_by="self_cpu_time_total")`, "self" time means

- (A) time including all child ops
- (B) time spent in the op itself, excluding its children
- (C) the first call only
- (D) GPU time

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Sorting by self time finds the ops that actually do the work.

- (A) is "total" time.
- (C), (D) Not what it means.

</details>

**Q94 (multiple — select all that apply).** Which `torch.profiler` features exist?

- (A) `record_function("name")` to label regions
- (B) `profile_memory=True`
- (C) `export_chrome_trace("trace.json")` for a timeline
- (D) `schedule(wait, warmup, active)` for profiling a few steps of a long run
- (E) Automatic code optimization

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) are standard features.
- (E) The profiler only measures.

</details>

**Q95 (single).** Model FLOP utilization (MFU) is

- (A) achieved FLOP/s divided by hardware peak FLOP/s
- (B) memory used divided by memory available
- (C) number of GPUs used
- (D) loss per FLOP

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) are other quantities.

</details>

**Q96 (single).** In the chapter's profile of a small MLP training step, which ops dominated self CPU time?

- (A) `aten::gelu`
- (B) `aten::mm` and `aten::addmm` (matmuls)
- (C) The optimizer
- (D) Python overhead

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** About 57% and 26%.

- (A) came next.
- (C), (D) were small at these sizes.

</details>

**Q97 (multiple — select all that apply).** On a GPU profiler timeline, which observations indicate CPU-side problems?

- (A) Long gaps between kernels
- (B) Many tiny kernels each shorter than their launch overhead
- (C) A `cudaStreamSynchronize` or `cudaMemcpy` (device-to-host) call each step
- (D) One long matmul kernel taking most of the step
- (E) Kernels running back-to-back with no gaps

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) show the GPU waiting for the CPU (overhead or synchronization).
- (D) A compute-bound step; the GPU is busy.
- (E) The healthy pattern.

</details>

**Q98 (multiple — select all that apply).** Which `DataLoader` options improve input-pipeline throughput?

- (A) `num_workers > 0`
- (B) `persistent_workers=True`
- (C) `pin_memory=True` (for GPU training)
- (D) `prefetch_factor`
- (E) `shuffle=False` always

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) overlap and amortize data preparation.
- (E) Shuffling is about statistics, not throughput; you usually want it for training.

</details>

**Q99 (single).** In section 23.10, fetching whole batches with one indexing operation was about how much faster than per-item `__getitem__` plus default collation, for in-memory data?

- (A) Same speed
- (B) About 5×
- (C) About 100×
- (D) Slower

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** 205.5 ms versus 40.1 ms per epoch in our run.

- (A), (C), (D) don't match.

</details>

**Q100 (multiple — select all that apply).** A training job shows low GPU utilization. Which checks follow the chapter's method?

- (A) Iterate the `DataLoader` alone and compare its throughput with the training step
- (B) Profile a few steps and look for gaps and synchronizations
- (C) Look for `.item()` calls or prints in the inner loop
- (D) Immediately buy faster GPUs
- (E) Check for graph breaks if the model is compiled

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) measure before changing anything.
- (D) A faster GPU would idle even more.

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can diagnose and fix performance problems systematically. |
| 75–89 | Solid: revisit `torch.compile` internals and mixed precision details where you slipped. |
| 60–74 | Developing: rerun the chapter's benchmarks on your own machine and redo the exercises. |
| below 60 | Reread [Chapter 23](../chapters/23-performance.md), starting with the three regimes of section 23.1. |
