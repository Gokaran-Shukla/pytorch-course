# Chapter 24 quiz — Distributed training

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 24](../chapters/24-distributed-training.md), grouped by concept. *Single* questions have exactly one correct option; *multiple — select all that apply* questions have one or more. Decide before opening each explanation; every option is discussed. Outputs quoted in the answers come from running the chapter's 2-process gloo examples with PyTorch 2.x on a CPU.

## Part A — Forms of parallelism and communication cost (Q1–Q12)

**Q1 (single).** Your model and its Adam state fit comfortably on one GPU, but training takes two weeks. The first parallelism to try is

- (A) pipeline parallelism
- (B) data parallelism (DDP)
- (C) tensor parallelism
- (D) expert parallelism

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** When memory is not the problem, replicate the model and split the batch.

- (A) and (C) split the model, which is only needed when it does not fit or a layer is too slow; they add communication on the critical path.
- (D) applies to mixture-of-experts models only.

</details>

**Q2 (multiple — select all that apply).** Which forms of parallelism split the *model* (rather than only the data)?

- (A) Tensor parallelism
- (B) Pipeline parallelism
- (C) DDP
- (D) FSDP / ZeRO-3 (parameters are sharded)
- (E) Expert parallelism

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) splits weight matrices; (B) splits layers; (D) shards parameter storage (though each rank still computes the whole model on its data); (E) places experts on different ranks.
- (C) replicates the full model on every rank.

</details>

**Q3 (single).** In the $\alpha$–$\beta$ model, sending $n$ bytes costs

- (A) $\alpha n+\beta$
- (B) $\alpha+n\beta$, with $\alpha$ the latency and $\beta$ the inverse bandwidth
- (C) $n/\alpha$
- (D) $\alpha\beta n$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) swaps the roles.
- (C), (D) have the wrong form and units.

</details>

**Q4 (single).** How many bytes does each rank *send* in a ring all-reduce of $n$ bytes over $p$ ranks?

- (A) $n$
- (B) $2(p-1)n/p$
- (C) $(p-1)n$
- (D) $pn$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $p-1$ reduce-scatter steps plus $p-1$ all-gather steps, each sending one chunk of $n/p$. Exercise 24.6 counted 1500 elements for $p=4$, $n=1000$.

- (A) is a lower-bound-like intuition but not the ring's volume.
- (C) is what the root of a naive gather sends or receives.
- (D) is larger still.

</details>

**Q5 (single).** As $p\to\infty$, the bandwidth term of ring all-reduce tends to

- (A) 0
- (B) $2n\beta$, independent of $p$
- (C) $pn\beta$
- (D) $\infty$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $2\frac{p-1}{p}n\beta\to2n\beta$ — the reason data parallelism scales.

- (A), (C), (D) don't follow from the formula.

</details>

**Q6 (multiple — select all that apply).** In the chapter's model with 1.4 GB of gradients, which statements hold?

- (A) The naive gather-and-broadcast time grows linearly with $p$.
- (B) The ring time saturates near 0.117 s.
- (C) The ring's bus bandwidth stays near the link bandwidth (24–25 GB/s).
- (D) For a 4 KB tensor on 512 ranks, the latency term dominates.
- (E) The ring is slower than naive for $p=2$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) 0.112 s at $p=2$ to 57.2 s at $p=512$.
- (B), (C) As printed.
- (D) 5.11 ms latency versus 0.32 µs bandwidth.
- (E) False: 0.056 s versus 0.112 s.

</details>

**Q7 (single).** Why does DDP bucket many small gradients into larger messages?

- (A) To reduce the bandwidth term
- (B) To amortize the per-message latency $\alpha$
- (C) To reduce memory
- (D) Because NCCL cannot send small tensors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The bandwidth term depends on total bytes, which bucketing does not change; the number of messages is what shrinks.

- (A) Same total bytes.
- (C) Buckets cost some memory.
- (D) Small messages are possible, just inefficient.

</details>

**Q8 (multiple — select all that apply).** Which definitions are correct?

- (A) World size: total number of processes.
- (B) Local rank: a process's index within its node, used to pick its GPU.
- (C) Rank: the number of GPUs per node.
- (D) Process group: a set of ranks that communicate together.
- (E) Collective: an operation in which every rank of the group participates.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) Rank is a process's global index $0,\dots,p-1$.

</details>

**Q9 (multiple — select all that apply).** Which statements about backends are correct?

- (A) NCCL is the standard choice for NVIDIA GPU tensors.
- (B) gloo works with CPU tensors and is what the chapter's demos use.
- (C) MPI is available only if PyTorch was built with MPI support.
- (D) `tcp://` is a backend.
- (E) Changing from gloo to NCCL requires rewriting all collective calls.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D) `tcp://` is an init method (rendezvous), not a backend.
- (E) The collective API is the same; only the backend string and tensor devices change.

</details>

**Q10 (single).** "3D parallelism" usually refers to combining

- (A) three GPUs
- (B) data (or FSDP), tensor and pipeline parallelism
- (C) three backends
- (D) three optimizers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Expressed in PyTorch with a multi-dimensional `DeviceMesh`.

- (A), (C), (D) are unrelated.

</details>

**Q11 (multiple — select all that apply).** Why is tensor parallelism normally confined to a single node?

- (A) Its all-reduces sit on the critical path of every layer.
- (B) It needs very high-bandwidth, low-latency links such as NVLink.
- (C) It cannot run across nodes at all.
- (D) Inter-node networks are usually much slower than intra-node links.
- (E) It requires the gloo backend.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C) It *can* run across nodes, just inefficiently.
- (E) It runs on any backend; production uses NCCL.

</details>

**Q12 (single).** For small messages, NCCL often switches from ring to tree algorithms because

- (A) trees use less bandwidth
- (B) the ring's latency term $2(p-1)\alpha$ grows linearly with $p$, while a tree's grows like $\log p$
- (C) rings are incorrect for small messages
- (D) trees avoid floating-point rounding

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Trees are not more bandwidth-efficient than rings for large messages.
- (C) Rings are correct for any size.
- (D) Both reorder sums.

</details>

## Part B — `torch.distributed` basics (Q13–Q24)

**Q13 (single).** With `init_method="env://"`, which environment variables must be set?

- (A) `CUDA_VISIBLE_DEVICES` only
- (B) `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE`
- (C) `OMP_NUM_THREADS`
- (D) `LOCAL_RANK` only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `torchrun` sets them all.

- (A), (C) are unrelated to rendezvous.
- (D) is set by `torchrun` but is not what `env://` reads for the group.

</details>

**Q14 (multiple — select all that apply).** Which are valid ways to initialize a process group?

- (A) `init_method="env://"`
- (B) `init_method="tcp://host:port"` with explicit rank and world size
- (C) `init_method="file:///shared/path"`
- (D) passing a `store=` such as `dist.TCPStore`
- (E) `init_method="http://..."`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) is not a supported init method.

</details>

**Q15 (single).** Why must the `mp.spawn(...)` call be inside `if __name__ == "__main__":`?

- (A) For speed.
- (B) `spawn` starts fresh interpreters that import the script; without the guard each child would spawn children again.
- (C) gloo requires it.
- (D) To set the rank.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) are not the reason.

</details>

**Q16 (single).** In the chapter's hello-world, rank 0 and rank 1 all-reduce `rank + 1`. Each holds afterwards

- (A) its own value
- (B) 3.0
- (C) 2.0
- (D) 1.5

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1+2=3$ (SUM is the default op).

- (A) would mean no communication.
- (C) is rank 1's value; (D) the average.

</details>

**Q17 (multiple — select all that apply).** Which practices avoid problems when several processes print?

- (A) Gather results to rank 0 (e.g. `all_gather_object`) and print only there.
- (B) Let every rank print freely and parse the interleaved output.
- (C) Prefix log lines with the rank when every rank must log.
- (D) Write per-rank log files.
- (E) Use `print` inside collectives.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (B) Output interleaves nondeterministically.
- (E) Meaningless.

</details>

**Q18 (single).** Two jobs on the same node use the same `MASTER_PORT`. What can happen?

- (A) Nothing.
- (B) The second fails to bind the port or joins the wrong rendezvous.
- (C) Both run twice as fast.
- (D) The ranks are renumbered automatically.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Use a free port per job (the chapter's `free_port()` helper, or `torchrun --standalone`).

- (A), (C), (D) are not what happens.

</details>

**Q19 (multiple — select all that apply).** For NCCL training with one GPU per process, which steps are required or strongly recommended?

- (A) `torch.cuda.set_device(local_rank)` before the first collective
- (B) Moving the model to `cuda:local_rank` before wrapping it in DDP
- (C) `DDP(model, device_ids=[local_rank])`
- (D) `torch.cuda.empty_cache()` before every collective
- (E) Seeding every rank with the same seed to make data identical

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Otherwise every rank defaults to GPU 0.
- (B), (C) Standard single-device-per-process DDP.
- (D) Unnecessary and slow.
- (E) Ranks must see *different* data; identical initial weights are ensured by DDP's broadcast.

</details>

**Q20 (multiple — select all that apply).** About the `*_object` collectives (`all_gather_object`, `broadcast_object_list`, ...):

- (A) They send arbitrary picklable Python objects.
- (B) They are convenient for metadata and metrics.
- (C) They are the fastest way to send tensors.
- (D) They unpickle data, so they must not be used with untrusted peers.
- (E) They are collectives: every rank must call them.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) Pickling is slow; use tensor collectives for data.

</details>

**Q21 (multiple — select all that apply).** About ending a distributed program:

- (A) `dist.destroy_process_group()` releases the group's resources.
- (B) Recent versions warn at exit if it was not called.
- (C) It kills the other processes.
- (D) It should be called by every rank at the end.
- (E) It deletes checkpoints.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (C), (E) are not its effects.

</details>

**Q22 (multiple — select all that apply).** About the rendezvous with `env://`:

- (A) Rank 0 hosts a TCP key-value store at `MASTER_ADDR:MASTER_PORT`.
- (B) The other ranks connect to that store.
- (C) An external server must be started separately.
- (D) All ranks must agree on `WORLD_SIZE`.
- (E) The store is used for the handshake, not for gradient traffic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) No separate server is needed in the default setup.

</details>

**Q23 (multiple — select all that apply).** `dist.new_group(ranks=[0, 1])` creates a subgroup. Which are true?

- (A) Collectives can then be restricted to those ranks with `group=`.
- (B) All ranks of the default group must call `new_group`, even those not in it.
- (C) Subgroups are how tensor-parallel and data-parallel dimensions communicate separately.
- (D) A rank can belong to only one group.
- (E) `DeviceMesh` creates such subgroups for each mesh dimension.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) A rank typically belongs to several groups (e.g. its TP group and its DP group).

</details>

**Q24 (single).** What does `torch.set_num_threads(1)` inside each spawned worker achieve in the chapter's demos?

- (A) It makes the collective faster.
- (B) It avoids oversubscribing the cores when several processes share a machine.
- (C) It is required by gloo.
- (D) It disables autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The same reason `torchrun` sets `OMP_NUM_THREADS=1` by default.

- (A), (C), (D) are not the purpose.

</details>

## Part C — Collectives (Q25–Q38)

**Q25 (single).** Rank 0 holds `[0,1,2,3]`, rank 1 holds `[10,11,12,13]`. After `all_reduce` with SUM, both hold

- (A) `[10, 12, 14, 16]`
- (B) `[0, 1, 2, 3, 10, 11, 12, 13]`
- (C) `[5, 6, 7, 8]`
- (D) `[10, 11, 12, 13]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) is all-gather; (C) is AVG; (D) is MAX (or broadcast from rank 1).

</details>

**Q26 (single).** Same inputs as Q25. After `reduce_scatter_tensor` (SUM) into a 2-element output, rank 1 holds

- (A) `[10, 12]`
- (B) `[14, 16]`
- (C) `[12, 13]`
- (D) `[2, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The sum of the second halves $[2,3]+[12,13]$; rank 0 gets `[10, 12]`.

- (A) is rank 0's result.
- (C), (D) are unreduced halves.

</details>

**Q27 (single).** Same inputs. After `all_to_all_single`, rank 0 holds

- (A) `[0, 1, 10, 11]`
- (B) `[2, 3, 12, 13]`
- (C) `[0, 1, 2, 3]`
- (D) `[10, 12, 14, 16]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Rank 0 receives chunk 0 from every rank — a block transpose.

- (B) is rank 1's result.
- (C) is its own input; (D) the all-reduce.

</details>

**Q28 (multiple — select all that apply).** Which identities hold?

- (A) all-reduce = reduce-scatter followed by all-gather
- (B) reduce-scatter result on rank $r$ = slice $r$ of the all-reduce result
- (C) all-gather = broadcast from every rank in turn (in result, not cost)
- (D) all-to-all = all-reduce
- (E) broadcast = scatter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.** Verified in Exercise 24.5 for (A) and (B).

- (D) all-to-all permutes, it doesn't reduce.
- (E) broadcast sends the same tensor to all; scatter sends a different piece to each.

</details>

**Q29 (single).** Which `ReduceOp` gives the element-wise average directly?

- (A) `SUM`
- (B) `AVG`
- (C) `MAX`
- (D) `PRODUCT`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It produced `[5, 6, 7, 8]` in the chapter (supported by gloo in this version; some backends only support it on GPU).

- (A) then divide by world size gives the same.
- (C), (D) are different reductions.

</details>

**Q30 (multiple — select all that apply).** About `async_op=True`:

- (A) The call returns a `Work` handle immediately.
- (B) `work.wait()` must be called before using the result.
- (C) It allows communication to overlap with computation.
- (D) The result is guaranteed to be ready when the call returns.
- (E) DDP uses asynchronous all-reduces internally.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) is the definition of a *synchronous* call.

</details>

**Q31 (single).** Two ranks each want to send a tensor to the other at the same time. Which is the safe pattern?

- (A) Both call blocking `send` first, then `recv`.
- (B) `dist.batch_isend_irecv` with an `isend` and an `irecv` `P2POp` on each rank, then wait on all requests.
- (C) Use `broadcast`.
- (D) Use `barrier`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) can deadlock if sends block until matched.
- (C) is a different pattern (one source).
- (D) moves no data.

</details>

**Q32 (single).** On NCCL, `work.wait()` of an asynchronous collective

- (A) blocks the CPU until completion
- (B) makes the current CUDA stream wait for the collective, without necessarily blocking the CPU
- (C) cancels the collective
- (D) is a no-op

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** CPU blocking happens only if you then synchronize (e.g. `.item()`).

- (A) is gloo-like behaviour.
- (C), (D) are wrong.

</details>

**Q33 (multiple — select all that apply).** Which situations hang a job?

- (A) A collective inside `if rank == 0:`
- (B) Ranks calling collectives in different orders
- (C) Every rank calling the same collectives in the same order
- (D) One rank raising an exception while the others enter the next collective
- (E) Ranks with different numbers of batches in DDP

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) is correct usage.

</details>

**Q34 (single).** In the chapter's ring all-reduce with 2 ranks, the difference to `dist.all_reduce` was

- (A) about 1
- (B) 0.00e+00
- (C) `nan`
- (D) 1e-2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With 2 ranks each element is the sum of two numbers in either order — identical. With 4 ranks (Exercise 24.6) the error was 4.8e-07 from reordering.

- (A), (C), (D) don't match.

</details>

**Q35 (single).** In the ring reduce-scatter phase, after $p-1$ steps rank $r$ owns the fully reduced chunk

- (A) $r$
- (B) $(r+1)\bmod p$
- (C) $(r-1)\bmod p$
- (D) all chunks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** With the indexing of section 24.4.2, the last chunk received and accumulated by rank $r$ is $(r-(p-2)-1)\bmod p=(r+1)\bmod p$. (Other indexing conventions shift this label; what matters is that each rank owns a different reduced chunk.)

- (A), (C) don't match this indexing.
- (D) Only after the all-gather phase.

</details>

**Q36 (multiple — select all that apply).** `scatter(out, scatter_list, src=0)`:

- (A) needs `scatter_list` only on the source rank
- (B) gives rank $r$ the $r$-th element of the list
- (C) sums the pieces
- (D) is a collective that every rank calls
- (E) in the chapter gave rank 1 the values `[200, 201]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) No reduction happens.

</details>

**Q37 (single).** Implementing all-gather by writing into one's slot of a zero buffer and all-reducing works, but compared with a real ring all-gather it communicates

- (A) the same amount
- (B) about twice as much
- (C) half as much
- (D) $p^2$ times as much

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** All-reduce of a $pn$ buffer sends $2(p-1)n$ elements per rank versus $(p-1)n$ for all-gather.

- (A), (C), (D) don't match the analysis of Exercise 24.4.

</details>

**Q38 (single).** `dist.barrier()` guarantees that

- (A) all GPU kernels have finished
- (B) every rank of the group has reached the barrier before any continues
- (C) all files are flushed to disk
- (D) gradients are averaged

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Used in the chapter so that no rank reads the checkpoint before rank 0 wrote it.

- (A) It is not a device synchronization in general.
- (C), (D) are not implied.

</details>

## Part D — Data parallelism and DDP (Q39–Q54)

**Q39 (single).** With equal shards and a mean loss, the full-batch gradient equals

- (A) the sum of the local gradients
- (B) the average of the local gradients
- (C) the local gradient of rank 0
- (D) the maximum of the local gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) is $p$ times too large.
- (C), (D) ignore the other shards.

</details>

**Q40 (multiple — select all that apply).** Why must replicas start from identical parameters?

- (A) Identical averaged updates then keep them identical forever.
- (B) Otherwise each replica keeps its initial difference and the averaged gradient mixes gradients from different points.
- (C) DDP broadcasts from rank 0 at construction to ensure this.
- (D) It is only cosmetic.
- (E) Exercise 24.8 found a difference of 0.683 between replicas after 50 steps without the broadcast.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) It is essential for correctness.

</details>

**Q41 (single).** Rank 0 has 30 samples and rank 1 has 10. Averaging the two local *mean* gradients

- (A) equals the full-batch gradient
- (B) weights rank 1's samples three times as much as rank 0's
- (C) ignores rank 1
- (D) doubles the gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Each of rank 1's samples gets weight $1/20$, each of rank 0's $1/60$. Sum the sums and divide by 40 instead.

- (A) only with equal shards.
- (C), (D) are wrong.

</details>

**Q42 (multiple — select all that apply).** What does DDP do?

- (A) Broadcasts parameters and buffers from rank 0 at construction
- (B) Groups parameters into buckets
- (C) Launches asynchronous all-reduces from autograd hooks as buckets become ready
- (D) Averages gradients into `param.grad` before the optimizer step
- (E) Replaces the optimizer with a distributed one

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) The optimizer is ordinary and local.

</details>

**Q43 (single).** In which order do gradients typically become ready in backward?

- (A) First layer first
- (B) Last layer first
- (C) Random order
- (D) All at once

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 24.12's hooks fired from the output layer `(1,)` back to the first layer `(32, 10)`. That's why DDP buckets parameters in roughly reverse order.

- (A), (C), (D) are not how backpropagation proceeds.

</details>

**Q44 (multiple — select all that apply).** Why is `nn.DataParallel` not recommended compared with DDP?

- (A) It is single-process and multi-threaded, limited by the Python GIL.
- (B) It re-replicates the model to every GPU at each step.
- (C) It gives incorrect gradients.
- (D) It gathers outputs on one device, creating an imbalance.
- (E) It cannot span multiple nodes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) Its gradients are correct, just slowly obtained.

</details>

**Q45 (multiple — select all that apply).** About `DistributedSampler`:

- (A) All ranks use the same seed so their permutations agree.
- (B) Rank $r$ gets every $p$-th index starting at $r$ (after shuffling).
- (C) Without `drop_last` it pads by repeating samples.
- (D) `set_epoch(epoch)` must be called each epoch to change the order.
- (E) Each rank shuffles independently with its own seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) That would make the shards overlap.

</details>

**Q46 (single).** With 10 samples, 3 replicas, `shuffle=False`, `drop_last=False`, rank 1 gets

- (A) `[1, 4, 7]`
- (B) `[1, 4, 7, 0]`
- (C) `[3, 4, 5]`
- (D) `[1, 4, 7, 10]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The list is padded to 12 with `0, 1`; rank 1 takes indices 1, 4, 7, 10 of `[0..9, 0, 1]`, i.e. `[1, 4, 7, 0]`.

- (A) is the `drop_last=True` result.
- (C) would be contiguous blocks.
- (D) Index 10 doesn't exist.

</details>

**Q47 (single).** You forget `sampler.set_epoch(epoch)`. Then

- (A) training crashes
- (B) every epoch uses the same permutation
- (C) ranks get overlapping data
- (D) the sampler stops shuffling entirely

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter shows a new sampler repeating `[4, 5, 0, 2]`.

- (A), (C), (D) don't happen; it still shuffles, once.

</details>

**Q48 (multiple — select all that apply).** Correct checkpointing with DDP:

- (A) Save on rank 0 only.
- (B) Save `model.module.state_dict()` to avoid the `module.` prefix.
- (C) `dist.barrier()` before other ranks read the file.
- (D) Every rank saves to the same path at the same time.
- (E) Load with `map_location` appropriate to each rank's device.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) Race conditions and corrupted files.

</details>

**Q49 (single).** Inside `with model.no_sync():`, DDP

- (A) disables backward
- (B) skips the gradient all-reduce and only accumulates local gradients
- (C) broadcasts parameters
- (D) stops the optimizer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The next backward outside the context all-reduces the accumulated gradients.

- (A), (C), (D) are not its effects.

</details>

**Q50 (single).** With 4 micro-batches of gradient accumulation, the chapter counted bucket all-reduces

- (A) 4 without `no_sync`, 1 with it
- (B) 1 without, 4 with
- (C) 4 in both cases
- (D) 0 with `no_sync`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** And the accumulated gradients were identical.

- (B) is reversed.
- (C) ignores `no_sync`.
- (D) The final micro-batch still synchronizes.

</details>

**Q51 (multiple — select all that apply).** When is `find_unused_parameters=True` needed?

- (A) When some parameters receive no gradient in some iterations
- (B) Always
- (C) With conditional branches that skip submodules
- (D) It has no cost
- (E) Without it, DDP may wait for buckets that never fill or raise an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (B) Only when needed: it costs an extra graph traversal.
- (D) False, see (B).

</details>

**Q52 (single).** What does `gradient_as_bucket_view=True` do?

- (A) Makes gradients views into DDP's communication buckets, saving memory and a copy
- (B) Disables bucketing
- (C) Averages gradients twice
- (D) Moves gradients to the CPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) are not what it does.

</details>

**Q53 (multiple — select all that apply).** About BatchNorm under DDP:

- (A) Each rank normalizes with its local batch statistics by default.
- (B) `nn.SyncBatchNorm.convert_sync_batchnorm` synchronizes statistics across ranks.
- (C) SyncBatchNorm requires CUDA tensors (on CPU it raises an error).
- (D) Running statistics are broadcast from rank 0 at each forward by default.
- (E) DDP automatically synchronizes batch statistics.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Only the *buffers* are broadcast; the per-batch statistics are local unless you use SyncBatchNorm.

</details>

**Q54 (single).** In the chapter's DDP script, the result compared with a single-process replay of the same global batches differed by

- (A) about 1e-2
- (B) exactly 0
- (C) 1e-4
- (D) it diverged

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `0.00e+00` for 2 ranks on CPU; expect rounding-level differences in general.

- (A), (C), (D) don't match.

</details>

## Part E — Launching and multi-node (Q55–Q62)

**Q55 (single).** What does `torchrun --standalone --nproc_per_node=4 train.py` do?

- (A) Starts 4 copies of `train.py` with a local rendezvous and sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`
- (B) Starts one process with 4 threads
- (C) Requires SLURM
- (D) Compiles the script

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) are incorrect.

</details>

**Q56 (multiple — select all that apply).** Which environment variables did the chapter's `torchrun` example show for rank 1?

- (A) `RANK='1'`
- (B) `LOCAL_RANK='1'`
- (C) `WORLD_SIZE='2'`
- (D) `LOCAL_WORLD_SIZE='2'`
- (E) `MASTER_ADDR='localhost'`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D, E.** All five as printed.

</details>

**Q57 (multiple — select all that apply).** On a 2-node job with 8 GPUs per node:

- (A) `RANK` ranges from 0 to 15.
- (B) `LOCAL_RANK` ranges from 0 to 7 on each node.
- (C) The GPU is selected with `LOCAL_RANK`.
- (D) The GPU is selected with `RANK`.
- (E) `WORLD_SIZE` is 16.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) `RANK` 8–15 would refer to GPUs that don't exist on the second node.

</details>

**Q58 (multiple — select all that apply).** For a multi-node `torchrun`, which options configure the rendezvous?

- (A) `--rdzv_backend=c10d`
- (B) `--rdzv_endpoint=host:port`
- (C) `--rdzv_id=jobid`
- (D) `--nnodes=2`
- (E) `--max-restarts`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) controls fault tolerance (restarts), not the rendezvous itself.

</details>

**Q59 (single).** In the SLURM template, `--ntasks-per-node=1` is used together with `torchrun --nproc_per_node=4` because

- (A) SLURM needs one task per node
- (B) one `torchrun` launcher per node starts the 4 workers; also setting `--ntasks-per-node=4` would start 16 processes per node
- (C) torchrun cannot run more than one process
- (D) it saves memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) SLURM allows many tasks per node.
- (C) False.
- (D) Not the reason.

</details>

**Q60 (single).** `--nnodes=1:4` in `torchrun` means

- (A) exactly 1 or 4 nodes
- (B) elastic: between 1 and 4 nodes may participate
- (C) 1 GPU per 4 nodes
- (D) a typo

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) are wrong.

</details>

**Q61 (multiple — select all that apply).** A multi-node job fails to connect although `MASTER_ADDR` is correct. Possible fixes:

- (A) Set `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to the fast network interface
- (B) Check firewall rules for `MASTER_PORT`
- (C) Use `NCCL_DEBUG=INFO` to inspect the chosen interface
- (D) Increase the learning rate
- (E) Ensure every node runs the same command with the same `rdzv_id`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) is unrelated.

</details>

**Q62 (single).** Why does `torchrun` set `OMP_NUM_THREADS=1` unless you set it?

- (A) To avoid CPU oversubscription with several processes per node
- (B) Because NCCL requires it
- (C) For determinism
- (D) To disable data loading

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Tune it to cores ÷ processes for CPU-heavy work.

- (B), (C), (D) are not the reason.

</details>

## Part F — Sharded data parallelism: ZeRO and FSDP (Q63–Q76)

**Q63 (single).** ZeRO-1 shards

- (A) parameters
- (B) gradients
- (C) optimizer states
- (D) activations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** ZeRO-2 adds gradients, ZeRO-3 adds parameters.

- (A), (B) belong to later stages; (D) is not sharded by ZeRO.

</details>

**Q64 (single).** Per-rank model state for ZeRO-3 with mixed-precision Adam is about

- (A) $16N$
- (B) $16N/p$
- (C) $4N+12N/p$
- (D) $2N$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) is DDP; (C) is ZeRO-1; (D) is the replicated 16-bit weights alone.

</details>

**Q65 (multiple — select all that apply).** For a 7B model on 64 ranks, the chapter's calculator gave:

- (A) DDP: 104.3 GiB per rank
- (B) ZeRO-1: 27.3 GiB
- (C) ZeRO-2: 14.5 GiB
- (D) ZeRO-3: 1.6 GiB
- (E) ZeRO-3 at 512 ranks: 13.0 GiB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) ZeRO-3 at 512 ranks is 0.2 GiB; 13.0 GiB is ZeRO-3 at 8 ranks (or ZeRO-2's floor).

</details>

**Q66 (single).** Why do ZeRO-1 and ZeRO-2 cost no extra communication compared with DDP?

- (A) They don't communicate.
- (B) All-reduce = reduce-scatter + all-gather: reduce-scatter gives each rank its gradient shard, and all-gathering the updated parameter shards replaces the second half of the all-reduce.
- (C) They compress gradients.
- (D) They use fewer ranks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) are incorrect.

</details>

**Q67 (single).** ZeRO-3/FSDP communicates about how much compared with DDP?

- (A) The same
- (B) About 1.5×, because parameters are all-gathered in both forward and backward
- (C) Half
- (D) $p$ times more

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) ignores the extra parameter all-gather.
- (C), (D) don't match.

</details>

**Q68 (multiple — select all that apply).** In the chapter's `ZeroRedundancyOptimizer` demo:

- (A) Plain Adam kept 12674 state elements on each rank.
- (B) With ZeRO-1, rank 0 kept 8192 and rank 1 4482 state elements.
- (C) The two ranks' state counts add up to the unsharded total.
- (D) The final parameters differed from plain Adam by about 1e-2.
- (E) The split is uneven because whole parameter tensors are assigned to ranks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) They matched exactly (`0.00e+00`).

</details>

**Q69 (single).** With FSDP2, `model[0].weight` after `fully_shard` is

- (A) an ordinary `nn.Parameter` holding the full weight
- (B) a `DTensor` with placement `Shard(dim=0)`, whose `to_local()` is the rank's shard
- (C) a `FlatParameter`
- (D) `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Each rank held a `(4, 4)` shard of the `(8, 4)` weight.

- (A) Not after sharding.
- (C) is FSDP1's representation.
- (D) Parameters still exist.

</details>

**Q70 (multiple — select all that apply).** During an FSDP forward and backward pass:

- (A) Each unit's parameters are all-gathered just before the unit runs.
- (B) Full parameters are freed after the unit's forward (reshard after forward).
- (C) Parameters are all-gathered again in backward.
- (D) Gradients are reduce-scattered so each rank keeps its shard.
- (E) Gradients are all-reduced and kept in full on every rank.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) That is DDP (or FSDP with `NO_SHARD`).

</details>

**Q71 (single).** What happens if you apply `fully_shard` only to the root module of a deep network?

- (A) Maximum memory saving
- (B) The whole model is one unit: all parameters are gathered at once, so peak memory during compute is not reduced
- (C) An error
- (D) Tensor parallelism

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Shard per block, then the root.

- (A) is the opposite.
- (C) It works, just badly.
- (D) Unrelated.

</details>

**Q72 (multiple — select all that apply).** Which FSDP1 `sharding_strategy` values correspond to which ZeRO stage?

- (A) `FULL_SHARD` — ZeRO-3
- (B) `SHARD_GRAD_OP` — ZeRO-2
- (C) `NO_SHARD` — DDP
- (D) `HYBRID_SHARD` — shard within a node, replicate across nodes
- (E) `FULL_SHARD` — ZeRO-1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) contradicts (A).

</details>

**Q73 (single).** The FSDP2 result in the chapter differed from single-process training by

- (A) 2.98e-08
- (B) 0.5
- (C) it was not compared
- (D) 1e-3

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Rounding-level agreement after 3 Adam steps.

- (B), (C), (D) don't match.

</details>

**Q74 (multiple — select all that apply).** Pitfalls with FSDP:

- (A) Creating the optimizer before `fully_shard`
- (B) Saving `model.state_dict()` with `torch.save` from rank 0, which holds only shards
- (C) Tied parameters split across different units
- (D) Applying `fully_shard` to each block and then the root
- (E) Using distributed checkpointing

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (D), (E) are the recommended practices.

</details>

**Q75 (single).** In Worked example 24.1 (ZeRO-2 by hand), each rank stored Adam state of size

- (A) $2\times195$
- (B) $2\times98$ (half of the padded 196 parameters)
- (C) $2\times49$
- (D) none

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) is unsharded; (C) would be 4 ranks; (D) Adam needs state.

</details>

**Q76 (single).** `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` in FSDP2 means

- (A) parameters are stored in bf16 permanently
- (B) all-gathered parameters used for compute are bf16, while gradient reduction happens in fp32
- (C) gradients are reduced in bf16
- (D) no effect on CPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Sharded fp32 master parameters remain; the gathered compute copies are cast.

- (A) Storage of the shards stays in the original dtype.
- (C) contradicts `reduce_dtype`.
- (D) It applies regardless of device.

</details>

## Part G — Tensor and pipeline parallelism (Q77–Q90)

**Q77 (single).** In a Megatron MLP $Y=\mathrm{GeLU}(XA)B$, the first matrix $A$ is split

- (A) by rows
- (B) by columns, so that GeLU can be applied to each shard without communication
- (C) not at all
- (D) randomly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** GeLU is elementwise, so $\mathrm{GeLU}(X[A_1,A_2])=[\mathrm{GeLU}(XA_1),\mathrm{GeLU}(XA_2)]$.

- (A) Row-splitting $A$ would require summing before the nonlinearity.
- (C), (D) are wrong.

</details>

**Q78 (single).** How many all-reduces does the forward pass of a Megatron MLP need?

- (A) 0
- (B) 1 (after the row-parallel second layer)
- (C) 2
- (D) one per neuron

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Plus one in the backward pass for the input gradient.

- (A), (C), (D) don't match.

</details>

**Q79 (multiple — select all that apply).** About Megatron's conjugate operators $f$ and $g$:

- (A) $f$: identity in forward, all-reduce in backward (before a column-parallel layer)
- (B) $g$: all-reduce in forward, identity in backward (after a row-parallel layer)
- (C) Without $f$, each rank's input gradient would contain only its own partial contribution
- (D) Both are all-reduce in both directions
- (E) They were implemented as small `torch.autograd.Function`s in the chapter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) That would double-count gradients.

</details>

**Q80 (single).** `nn.Linear` stores its weight as `(out_features, in_features)`. `ColwiseParallel` therefore shards the weight along

- (A) dimension 0
- (B) dimension 1
- (C) both
- (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** "Column-wise" refers to the output features of $Y=XW^\top$, which are the rows of `weight`. The chapter printed `Shard(dim=0)`; `RowwiseParallel` gave `Shard(dim=1)`.

- (B) is RowwiseParallel.
- (C), (D) are wrong.

</details>

**Q81 (multiple — select all that apply).** About `DeviceMesh` and `DTensor`:

- (A) A `DeviceMesh` is an $n$-dimensional array of ranks.
- (B) `DTensor` placements include `Shard(dim)`, `Replicate()` and `Partial()`.
- (C) A 2-D mesh `("dp", "tp")` supports FSDP over one dimension and TP over the other.
- (D) `DTensor` only works on GPUs.
- (E) `full_tensor()` gathers a sharded DTensor into a full tensor.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) The chapter ran DTensor on CPU with gloo.

</details>

**Q82 (single).** Sequence parallelism (Korthikanti et al.) extends tensor parallelism by

- (A) sharding layer norms and dropouts along the sequence dimension, replacing all-reduces by reduce-scatter/all-gather pairs
- (B) splitting the vocabulary
- (C) using pipelines
- (D) compressing gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Same communication volume, less activation memory.

- (B), (C), (D) are other techniques.

</details>

**Q83 (single).** The GPipe bubble fraction with $p$ stages and $m$ micro-batches is

- (A) $(p-1)/(m+p-1)$
- (B) $p/m$
- (C) $1/m$
- (D) $(m-1)/(m+p-1)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) are not the formula.

</details>

**Q84 (single).** For $p=4$ and $m=16$ the bubble is about

- (A) 0.04
- (B) 0.16
- (C) 0.43
- (D) 0.75

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $3/19=0.158$.

- (A) is $m=64$; (C) is $m=4$; (D) is $m=1$.

</details>

**Q85 (single).** With $p=8$ stages, how many micro-batches are needed for a bubble below 10%?

- (A) 8
- (B) 32
- (C) 64
- (D) 134

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** $7/(m+7)<0.1\iff m>63$ (Exercise 24.3).

- (D) is the threshold for 5%.
- (A), (B) are too few.

</details>

**Q86 (multiple — select all that apply).** Compared with GPipe, the 1F1B schedule:

- (A) has the same bubble
- (B) limits stored activations to at most $p-s$ micro-batches at stage $s$
- (C) runs all forwards before any backward
- (D) at stage 0 with $p=4$, $m=8$ starts `F0 F1 F2 F3 B0 F4 ...`
- (E) held `[4, 3, 2, 1]` micro-batches at most in the chapter's simulation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (C) describes GPipe.

</details>

**Q87 (single).** In the hand-written two-stage pipeline, why does rank 1 call `inp.requires_grad_()` on the received activation?

- (A) To save memory
- (B) So that `loss.backward()` computes `inp.grad`, the gradient to send back to stage 0
- (C) gloo requires it
- (D) To make the forward deterministic

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The received tensor is a new leaf with no history; marking it lets autograd compute its gradient.

- (A), (C), (D) are not the reason.

</details>

**Q88 (single).** Rank 0 receives the gradient `grad` of its stage's output. What does it call?

- (A) `loss.backward()`
- (B) `saved_output.backward(grad)`
- (C) `grad.backward()`
- (D) `optimizer.step(grad)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A vector-Jacobian product seeded with the downstream gradient ([Chapter 4](../chapters/04-autograd-basics.md)).

- (A) Rank 0 has no loss.
- (C) `grad` has no graph.
- (D) Not an API.

</details>

**Q89 (multiple — select all that apply).** In the hand-written pipeline, which choices make the accumulated gradient equal the full-batch mean gradient?

- (A) Each micro-batch loss is a sum divided by the full batch size
- (B) Each micro-batch loss is a mean over the micro-batch, with no further scaling
- (C) Gradients accumulate over micro-batches before the optimizer step
- (D) Stage 0 zeros its gradients after every micro-batch
- (E) Equivalently, use micro-batch means divided by the number of micro-batches (for equal-size micro-batches)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, E.**

- (B) would give $m$ times the gradient.
- (D) would discard all but the last micro-batch.

</details>

**Q90 (single).** Interleaved 1F1B reduces the bubble by

- (A) giving each device several non-consecutive stages (virtual stages)
- (B) using fewer micro-batches
- (C) removing the backward pass
- (D) compressing activations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The bubble shrinks by the number of virtual stages per device, at the cost of more communication.

- (B) would increase the bubble.
- (C), (D) are unrelated.

</details>

## Part H — Checkpointing, fault tolerance and debugging (Q91–Q100)

**Q91 (multiple — select all that apply).** About `torch.distributed.checkpoint` (DCP):

- (A) Each rank writes its own shards in parallel.
- (B) A metadata file describes how shards map to global tensors.
- (C) Checkpoints can be loaded with a different world size or parallelism layout.
- (D) It produces a single file written by rank 0.
- (E) The chapter's directory contained `.metadata`, `__0_0.distcp` and `__1_0.distcp`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) That is the DDP-style rank-0 `torch.save`, not DCP.

</details>

**Q92 (multiple — select all that apply).** About `dcp.save` and `dcp.load`:

- (A) They are collectives: every rank calls them.
- (B) `dcp.load` loads in place into the provided state dict.
- (C) They can load into a different world size or parallelism layout.
- (D) Only rank 0 calls them.
- (E) An asynchronous variant (`async_save`) lets training continue while files are written.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) contradicts (A).

</details>

**Q93 (multiple — select all that apply).** What should a resumable checkpoint of a long distributed job contain?

- (A) Model and optimizer state
- (B) Learning-rate scheduler state
- (C) Data-loader position and epoch
- (D) RNG states (per rank)
- (E) The process group object

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) Process groups are recreated at start-up; they are not serializable state.

</details>

**Q94 (single).** What does `TORCH_DISTRIBUTED_DEBUG=DETAIL` add?

- (A) Faster collectives
- (B) Consistency checks that all ranks call collectives with matching op types and shapes, and DDP unused-parameter reports
- (C) GPU kernel traces
- (D) Automatic restarts

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It adds overhead.
- (C), (D) are other tools.

</details>

**Q95 (single).** In the chapter's demo, `dist.monitored_barrier(timeout=3 s)` on rank 0 reported

- (A) nothing; it hung forever
- (B) "Rank 1 failed to pass monitoredBarrier in 3000 ms"
- (C) a segmentation fault
- (D) success

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It names the missing rank, unlike a plain barrier.

- (A) would be a plain barrier without a timeout.
- (C), (D) don't match.

</details>

**Q96 (multiple — select all that apply).** Which tools help debug a hanging job?

- (A) A timeout in `init_process_group`
- (B) `py-spy dump --pid` on each process
- (C) The NCCL flight recorder
- (D) `NCCL_DEBUG=INFO`
- (E) Increasing the batch size

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) is unrelated.

</details>

**Q97 (single).** A job hangs at the end of each epoch because rank 0 runs validation through the DDP-wrapped model while other ranks do not. The best fix is

- (A) add a `sleep`
- (B) run validation on every rank (sharded) or on the unwrapped `model.module` so no collectives are issued from one rank only
- (C) increase the timeout
- (D) switch to gloo

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C) hide the symptom or delay the error.
- (D) gloo hangs just the same.

</details>

**Q98 (multiple — select all that apply).** How can uneven numbers of batches per rank be handled?

- (A) `drop_last=True` so every rank has the same number of batches
- (B) DDP's `join` context manager
- (C) Padding the dataset (as `DistributedSampler` does by default)
- (D) Letting ranks finish at different times without any measure
- (E) Balancing work explicitly with a custom sampler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (D) leads to hangs in DDP's collectives.

</details>

**Q99 (single).** Elastic `torchrun` restarts failed workers. What must the training script do to benefit?

- (A) Nothing
- (B) Resume from the latest checkpoint at start-up
- (C) Disable checkpointing
- (D) Use a fixed `MASTER_PORT`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Otherwise each restart begins from scratch.

- (A), (C) lose progress.
- (D) is unrelated.

</details>

**Q100 (multiple — select all that apply).** Which rules prevent most distributed bugs?

- (A) Every rank executes the same sequence of collectives.
- (B) Rank-dependent code paths never contain collectives (or contain them on all ranks).
- (C) Fail fast: exceptions on one rank should abort the job rather than leave others waiting.
- (D) Verify against a single-process run on small problems, as every example in the chapter does.
- (E) Write checkpoints from all ranks to the same file.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (E) causes corrupted files; use rank 0 (DDP) or DCP (sharded).

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can design, implement and debug distributed training. |
| 75–89 | Solid: revisit ZeRO/FSDP and tensor/pipeline details where you slipped. |
| 60–74 | Developing: rerun every 2-process example and redo the exercises. |
| below 60 | Reread [Chapter 24](../chapters/24-distributed-training.md), starting with the collectives of section 24.3. |
