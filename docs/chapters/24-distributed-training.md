# Chapter 24 — Distributed training

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain the main forms of parallelism — data, tensor, pipeline, sequence/context and sharded data parallelism — and when each is needed.
    2. Use `torch.distributed`: process groups, backends, ranks, initialization, and every collective (all-reduce, broadcast, all-gather, reduce-scatter, all-to-all, point-to-point), synchronously and asynchronously.
    3. Model communication cost with the $\alpha$–$\beta$ model and derive the cost of ring all-reduce; implement it from point-to-point messages.
    4. Train with `DistributedDataParallel` correctly: samplers, `set_epoch`, gradient accumulation with `no_sync`, checkpointing on rank 0, and understand its bucketing and overlap internals.
    5. Explain ZeRO stages and FSDP, compute their memory savings, and run `ZeroRedundancyOptimizer` and FSDP2 (`fully_shard`).
    6. Implement Megatron-style tensor parallelism and a two-stage pipeline by hand, and use `DeviceMesh` and `parallelize_module`.
    7. Launch jobs with `torchrun` (single and multi-node, SLURM), and debug hangs, timeouts and mismatched collectives.

**Prerequisites:** [Chapter 8](08-losses-optimizers.md) (optimizers), [Chapter 9](09-data-pipelines.md) (data loading and samplers), [Chapter 10](10-training-loop.md) (training loop and checkpointing), [Chapter 23](23-performance.md) (memory accounting, CUDA streams).

---

When one device is not enough — because training takes too long, or because the model, its optimizer state and its activations do not fit in one device's memory — we spread the work over many devices and processes. PyTorch's answer is a layered stack: the low-level **`torch.distributed`** package provides process groups and collective communication; on top of it sit **`DistributedDataParallel`** (DDP), **Fully Sharded Data Parallel** (FSDP), **tensor and pipeline parallelism** APIs, **`DeviceMesh`/`DTensor`** abstractions, distributed checkpointing, and the **`torchrun`** launcher.

Every demonstration in this chapter runs on a laptop: we start 2 CPU processes with `torch.multiprocessing.spawn` and let them communicate through the **gloo** backend over the loopback interface. The code is identical to what runs on GPU clusters except for the backend (`nccl`) and the device placement; we point out each difference. Each example is guarded by `if __name__ == "__main__":` because `spawn` starts fresh Python interpreters that import the script.

## 24.1 Why and how to parallelize

### 24.1.1 Forms of parallelism

| Form | What is split | Communication | When you need it |
|---|---|---|---|
| **Data parallel** (DDP) | the batch: each worker holds a full model replica | all-reduce of gradients every step | model fits on one device; want throughput |
| **Sharded data parallel** (ZeRO, FSDP) | the batch, *and* parameters, gradients and optimizer states are sharded | reduce-scatter of gradients, all-gather of parameters | model state does not fit on one device |
| **Tensor parallel** (Megatron) | individual weight matrices, by rows/columns | all-reduce or all-gather of activations inside each layer | single layers too large or too slow; fast intra-node links |
| **Pipeline parallel** | the layers: consecutive stages on different devices | point-to-point activations and gradients between stages | very deep models across nodes |
| **Sequence / context parallel** | the sequence dimension of activations | all-gather/reduce-scatter or ring exchange of keys/values | very long sequences |
| **Expert parallel** (MoE) | experts of a mixture-of-experts layer | all-to-all of tokens | sparse models |

Large-model training combines several: e.g. tensor parallel within a node (fast NVLink), pipeline parallel across nodes, data/FSDP parallel across replicas — "3D" or "4D" parallelism, expressed in PyTorch with a multi-dimensional `DeviceMesh` (section 24.8).

### 24.1.2 Vocabulary

- **World size** $p$: total number of processes. **Rank**: a process's id in $\{0,\dots,p-1\}$. **Local rank**: its id within its node (used to pick the GPU). **Node**: a machine.
- **Process group**: a set of ranks that communicate; the default group contains all ranks; subgroups are created with `dist.new_group`.
- **Backend**: the communication library. **NCCL** for NVIDIA GPUs (fastest, GPU tensors only), **gloo** for CPU tensors (and limited GPU support), **MPI** if PyTorch was built with it. Ascend, XPU and other accelerators have their own backends.
- **Collective**: an operation in which *every* rank of a group participates (all-reduce, broadcast, ...). If one rank skips a collective, the others wait forever — the most common cause of distributed hangs.

### 24.1.3 The cost of communication

The simplest useful model (Hockney's $\alpha$–$\beta$ model) charges $\alpha+n\beta$ seconds to send $n$ bytes between two processes: $\alpha$ is the latency (microseconds) and $\beta=1/\text{bandwidth}$. Consider all-reducing a gradient of $n$ bytes over $p$ ranks:

- **Naive (gather to one rank, then broadcast)**: rank 0 receives $(p-1)n$ bytes and sends $(p-1)n$ bytes — the root's link is the bottleneck, time $\approx2(p-1)(\alpha+n\beta)$, growing linearly in $p$.
- **Ring all-reduce** (Patarasuk and Yuan, 2009; popularized for deep learning by Baidu and Horovod): arrange ranks in a ring and split the buffer into $p$ chunks. In the **reduce-scatter** phase, $p-1$ steps each send one chunk to the right neighbour and add the chunk received from the left; afterwards each rank owns one fully reduced chunk. In the **all-gather** phase, $p-1$ more steps circulate the reduced chunks. Every rank sends $2(p-1)\cdot n/p$ bytes in total:

$$
T_{\text{ring}}=2(p-1)\alpha+2\frac{p-1}{p}n\beta\ \xrightarrow{p\to\infty}\ 2n\beta .
$$

The bandwidth term is essentially independent of $p$ — that is what makes data parallelism scale. The latency term grows with $p$, which is why NCCL switches to tree algorithms for small messages and why DDP **buckets** many small gradients into larger messages.

```python
def naive_time(n_bytes, p, alpha, beta):
    return 2 * (p - 1) * (alpha + n_bytes * beta)

def ring_time(n_bytes, p, alpha, beta):
    return 2 * (p - 1) * alpha + 2 * (p - 1) / p * n_bytes * beta

alpha, bandwidth = 5e-6, 25e9              # 5 us latency, 25 GB/s links (illustrative numbers)
beta = 1 / bandwidth
n = 4 * 350e6                              # gradients of a 350M-parameter model in fp32: 1.4 GB
print(f"{'p':>4s} {'naive (s)':>10s} {'ring (s)':>10s} {'ring bus bandwidth (GB/s)':>26s}")
for p in (2, 4, 8, 64, 512):
    tr = ring_time(n, p, alpha, beta)
    print(f"{p:4d} {naive_time(n, p, alpha, beta):10.3f} {tr:10.3f} {2 * (p - 1) / p * n / tr / 1e9:26.1f}")
small = 4 * 1000                           # a 1000-element tensor
print(f"tiny 4 KB all-reduce on 512 ranks: ring latency term {2 * 511 * alpha * 1e3:.2f} ms "
      f"vs bandwidth term {2 * 511 / 512 * small * beta * 1e6:.2f} us")
```

**What you should see.** For 1.4 GB of gradients with 5 µs latency and 25 GB/s links, the naive scheme takes `0.112 s` at $p=2$ and grows linearly to `57.237 s` at $p=512$, while the ring takes `0.056 s` at $p=2$ and saturates near `0.117 s` — its bus bandwidth stays at about 24–25 GB/s for every $p$. For a tiny 4 KB tensor on 512 ranks, the ring's latency term (`5.11 ms`) dwarfs its bandwidth term (`0.32 us`). The "bus bandwidth" column — bytes each rank sends divided by time — is the metric `nccl-tests` reports; it should approach the link bandwidth for large messages.

## 24.2 `torch.distributed` basics

### 24.2.1 Initialization

Every process calls `dist.init_process_group(backend, ...)` once. The processes find each other through a **rendezvous**:

- `init_method="env://"` (the default): read `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `WORLD_SIZE` from environment variables — what `torchrun` sets for you.
- `init_method="tcp://host:port"` with explicit `rank` and `world_size`.
- `init_method="file:///shared/path"`: a file on a shared filesystem.
- An explicit `store=` (e.g. `dist.TCPStore`): a key-value store used for the handshake.

Rank 0 hosts the TCP store at `MASTER_ADDR:MASTER_PORT`; every other rank connects to it. After initialization, `dist.get_rank()` and `dist.get_world_size()` tell each process who it is. At the end, call `dist.destroy_process_group()`.

### 24.2.2 Hello, world

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    t = torch.tensor([float(rank + 1)])
    dist.all_reduce(t)                               # default op: SUM, in place
    info = {"rank": dist.get_rank(), "world": dist.get_world_size(),
            "backend": dist.get_backend(), "sum": t.item()}
    gathered = [None] * world_size
    dist.all_gather_object(gathered, info)           # collect results so that one rank prints
    if rank == 0:
        for g in gathered:
            print(g)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** Rank 0 prints both dictionaries: `{'rank': 0, 'world': 2, 'backend': 'gloo', 'sum': 3.0}` and the same for rank 1 — both ranks hold $1+2=3$ after the all-reduce. (You may also see harmless warnings on standard error about IPv6 sockets, depending on your network configuration.) Printing only from rank 0 (after gathering) avoids interleaved output from several processes.

!!! warning "Pitfalls"
    - Running the `mp.spawn` call without the `if __name__ == "__main__":` guard: each child re-imports the script and tries to spawn again.
    - Two jobs on the same node using the same `MASTER_PORT`: the second fails to bind or, worse, joins the first job's rendezvous. Use a free port per job.
    - Forgetting `destroy_process_group()`: recent versions warn at exit, and some backends leak resources.
    - With NCCL, forgetting `torch.cuda.set_device(local_rank)` before the first collective: every rank uses GPU 0.

## 24.3 Collective communication

### 24.3.1 The collectives

| Collective | Before (rank $r$ holds) | After |
|---|---|---|
| `broadcast(t, src)` | $t_{\text{src}}$ on src | every rank holds $t_{\text{src}}$ |
| `all_reduce(t, op)` | $t_r$ | every rank holds $\bigoplus_r t_r$ (SUM, AVG, MAX, MIN, PRODUCT, ...) |
| `reduce(t, dst, op)` | $t_r$ | only dst holds $\bigoplus_r t_r$ |
| `all_gather(list, t)` / `all_gather_into_tensor(out, t)` | $t_r$ | every rank holds $[t_0,\dots,t_{p-1}]$ |
| `gather(t, list, dst)` | $t_r$ | dst holds $[t_0,\dots,t_{p-1}]$ |
| `scatter(t, list, src)` | src holds $[s_0,\dots,s_{p-1}]$ | rank $r$ holds $s_r$ |
| `reduce_scatter_tensor(out, t, op)` | $t_r=[t_r^{(0)},\dots,t_r^{(p-1)}]$ | rank $r$ holds $\bigoplus_q t_q^{(r)}$ |
| `all_to_all_single(out, t)` | $t_r=[t_r^{(0)},\dots,t_r^{(p-1)}]$ | rank $r$ holds $[t_0^{(r)},\dots,t_{p-1}^{(r)}]$ (a transpose) |
| `barrier()` | — | all ranks have reached this point |

Two identities connect them and are the heart of ZeRO/FSDP: **all-reduce = reduce-scatter + all-gather**, and reduce-scatter gives each rank exactly the *shard* of the reduced gradient it needs to update its shard of the parameters.

The `*_object` variants (`all_gather_object`, `broadcast_object_list`, `gather_object`, `scatter_object_list`) send arbitrary picklable Python objects — convenient for metadata and metrics, slow for data, and insecure with untrusted peers (they unpickle).

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    out = {}
    x = torch.arange(4.0) + 10 * rank                # rank 0: [0,1,2,3]; rank 1: [10,11,12,13]

    t = x.clone(); dist.broadcast(t, src=1); out["broadcast from 1"] = t.tolist()
    t = x.clone(); dist.all_reduce(t, op=dist.ReduceOp.SUM); out["all_reduce SUM"] = t.tolist()
    t = x.clone(); dist.all_reduce(t, op=dist.ReduceOp.MAX); out["all_reduce MAX"] = t.tolist()
    t = x.clone(); dist.all_reduce(t, op=dist.ReduceOp.AVG); out["all_reduce AVG"] = t.tolist()
    g = torch.empty(2 * 4); dist.all_gather_into_tensor(g, x); out["all_gather_into_tensor"] = g.tolist()
    rs = torch.empty(2); dist.reduce_scatter_tensor(rs, x, op=dist.ReduceOp.SUM); out["reduce_scatter"] = rs.tolist()
    a2a = torch.empty(4); dist.all_to_all_single(a2a, x); out["all_to_all_single"] = a2a.tolist()
    sc = torch.empty(2)
    dist.scatter(sc, list(torch.tensor([100.0, 101.0, 200.0, 201.0]).chunk(2)) if rank == 0 else None, src=0)
    out["scatter from 0"] = sc.tolist()

    everything = [None] * world_size
    dist.all_gather_object(everything, out)
    if rank == 0:
        for key in out:
            print(f"{key:24s} rank0 {everything[0][key]}   rank1 {everything[1][key]}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** Rank 0 starts with `[0,1,2,3]` and rank 1 with `[10,11,12,13]`:

- `broadcast from 1`: both ranks hold `[10, 11, 12, 13]`;
- `all_reduce SUM`: both hold `[10, 12, 14, 16]`; `MAX`: `[10, 11, 12, 13]`; `AVG`: `[5, 6, 7, 8]`;
- `all_gather_into_tensor`: both hold the concatenation `[0, 1, 2, 3, 10, 11, 12, 13]`;
- `reduce_scatter`: rank 0 gets the sum of the first halves `[10, 12]`, rank 1 the sum of the second halves `[14, 16]` — the two halves of the all-reduce result;
- `all_to_all_single`: rank 0 gets the first halves of both ranks `[0, 1, 10, 11]`, rank 1 the second halves `[2, 3, 12, 13]`;
- `scatter from 0`: rank 0 gets `[100, 101]` and rank 1 `[200, 201]`.

### 24.3.2 Asynchronous collectives and point-to-point messages

Every collective accepts `async_op=True` and then returns a `Work` handle immediately; `work.wait()` blocks until the result is ready (on NCCL, `wait` makes the *current CUDA stream* wait, without blocking the CPU). This is how communication is overlapped with computation: launch the all-reduce of the last layer's gradients while computing the gradients of earlier layers — exactly what DDP does internally.

Point-to-point communication uses `send`/`recv` (blocking) and `isend`/`irecv` (non-blocking, returning `Work`), or `batch_isend_irecv` for a list of `P2POp`s, which avoids deadlocks when ranks send to each other simultaneously. Pipeline parallelism (section 24.9) is built on them.

```python
import os
import socket
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    # asynchronous all-reduce overlapped with local work
    grad = torch.full((1000,), float(rank + 1))
    work = dist.all_reduce(grad, async_op=True)
    local = torch.randn(200, 200) @ torch.randn(200, 200)      # "computation" while communicating
    work.wait()
    result = {"async all_reduce first element": grad[0].item(), "completed": work.is_completed()}

    # point-to-point: each rank sends its rank to the other (exchange without deadlock)
    send_buf = torch.tensor([float(rank)])
    recv_buf = torch.empty(1)
    peer = 1 - rank
    ops = [dist.P2POp(dist.isend, send_buf, peer), dist.P2POp(dist.irecv, recv_buf, peer)]
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    result["received from peer"] = recv_buf.item()

    # blocking send/recv in a fixed order
    if rank == 0:
        dist.send(torch.tensor([42.0]), dst=1)
    else:
        buf = torch.empty(1)
        dist.recv(buf, src=0)
        result["rank 1 got"] = buf.item()
    allres = [None] * world_size
    dist.all_gather_object(allres, result)
    if rank == 0:
        for r, res in enumerate(allres):
            print(f"rank {r}: {res}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** Both ranks report `async all_reduce first element: 3.0` and `completed: True`; rank 0 received `1.0` from its peer and rank 1 received `0.0`; rank 1 also got `42.0` from the blocking send.

!!! warning "Pitfalls"
    - Collectives must be called by *all* ranks of the group, in the *same order*, with compatible shapes. A rank-dependent `if` around a collective hangs the job.
    - Two ranks that both call a blocking `send` to each other before `recv` can deadlock (depending on buffer sizes); use `batch_isend_irecv` or order the calls by rank.
    - Reading an async collective's output before `wait()`: you may see stale data.
    - Using `all_gather_object` inside the training loop for tensors: it pickles and is slow; use tensor collectives.

## 24.4 Data parallelism by hand

### 24.4.1 Gradient averaging is exact

With $p$ ranks, each holding a full model replica and a different shard of the batch of $B=pb$ examples, the full-batch gradient of a mean loss is

$$
\nabla_\theta\frac1B\sum_{i=1}^{B}\ell_i=\frac1p\sum_{r=1}^{p}\underbrace{\nabla_\theta\frac1b\sum_{i\in\text{shard }r}\ell_i}_{g_r}.
$$

So: compute local gradients, **all-reduce with SUM and divide by $p$** (or `ReduceOp.AVG`), and every replica takes the same optimizer step from the same parameters — the replicas stay identical forever. This is all DDP does, plus engineering for speed. Two details matter: the parameters must start identical (broadcast from rank 0), and the loss must be a *mean over equal-sized shards* (with unequal shards or a sum-reduced loss, the weighting changes).

We verify the claim: two ranks train a linear model on their halves of a batch with hand-written gradient averaging, and the result matches a single process training on the full batch.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(64, 5, generator=g)
    Y = X @ torch.tensor([[1.0], [-2.0], [0.5], [3.0], [0.0]]) + 0.1 * torch.randn(64, 1, generator=g)
    return X, Y


def train(model, X, Y, steps, average_fn=None):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(model(X), Y).backward()
        if average_fn is not None:
            average_fn(model)
        opt.step()
    return model


def average_gradients(model):
    world = dist.get_world_size()
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world


def worker(rank, world_size, port, result_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(1234 + rank)                    # deliberately different init per rank...
    model = nn.Linear(5, 1)
    for p in model.parameters():                      # ...then make them identical: broadcast from rank 0
        dist.broadcast(p.data, src=0)
    X, Y = make_data()
    shard = slice(rank * 32, (rank + 1) * 32)
    train(model, X[shard], Y[shard], steps=50, average_fn=average_gradients)
    if rank == 0:
        result_queue.put([p.detach().tolist() for p in model.parameters()])   # plain lists: safe to pass
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), q), nprocs=2, join=True)
    ddp_params = [torch.tensor(v) for v in q.get()]
    # single-process reference with the same initialization as rank 0
    torch.manual_seed(1234)
    ref = nn.Linear(5, 1)
    X, Y = make_data()
    train(ref, X, Y, steps=50)
    for name, a, b in zip(("weight", "bias"), ddp_params, ref.parameters()):
        print(f"{name}: max |2-rank - 1-process| = {(a - b).abs().max().item():.2e}")
    print("learned weight:", [round(v, 3) for v in ddp_params[0].flatten().tolist()])
```

**What you should see.** The two-rank result agrees with single-process full-batch training to `5.82e-10` (weight) and `3.73e-09` (bias) — floating-point rounding only — and the learned weight `[0.997, -2.009, 0.477, 3.015, 0.001]` recovers the true coefficients `[1, -2, 0.5, 3, 0]`. Without the initial broadcast, the ranks would start from different weights (each seeded differently on purpose) and drift apart.

### 24.4.2 Ring all-reduce from point-to-point messages

To demystify the collective, we implement the ring algorithm of section 24.1.3 with `isend`/`irecv` and compare with `dist.all_reduce`. With $p$ ranks and the buffer split into $p$ chunks, in step $s$ of the reduce-scatter phase rank $r$ sends chunk $(r-s)\bmod p$ to rank $r+1$ and adds the chunk $(r-s-1)\bmod p$ received from rank $r-1$; in the all-gather phase it forwards completed chunks around the ring. We use 2 ranks here (each "ring" step is then an exchange with the only neighbour), but the code is written for any $p$ — Exercise 24.6 runs it with 4.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ring_all_reduce(t):
    """In-place SUM all-reduce of a 1-D tensor whose length is divisible by world size."""
    rank, p = dist.get_rank(), dist.get_world_size()
    chunks = list(t.chunk(p))                         # views into t
    right, left = (rank + 1) % p, (rank - 1) % p
    recv = torch.empty_like(chunks[0])
    # phase 1: reduce-scatter
    for s in range(p - 1):
        send_idx, recv_idx = (rank - s) % p, (rank - s - 1) % p
        reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, chunks[send_idx].contiguous(), right),
                                       dist.P2POp(dist.irecv, recv, left)])
        for r in reqs:
            r.wait()
        chunks[recv_idx] += recv
    # now rank r owns the fully reduced chunk (r + 1) % p
    # phase 2: all-gather
    for s in range(p - 1):
        send_idx, recv_idx = (rank + 1 - s) % p, (rank - s) % p
        reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, chunks[send_idx].contiguous(), right),
                                       dist.P2POp(dist.irecv, recv, left)])
        for r in reqs:
            r.wait()
        chunks[recv_idx].copy_(recv)
    return t


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(1000, generator=g)
    mine = ring_all_reduce(x.clone())
    ref = x.clone(); dist.all_reduce(ref)
    err = torch.tensor([(mine - ref).abs().max().item()])
    dist.all_reduce(err, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"world size {world_size}: max |ring - dist.all_reduce| over all ranks = {err.item():.2e}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** `world size 2: max |ring - dist.all_reduce| over all ranks = 0.00e+00`. The difference is at the level of floating-point reassociation (or exactly zero): addition order can differ between implementations.

## 24.5 `DistributedDataParallel`

### 24.5.1 What DDP does

`DistributedDataParallel(model)` turns the hand-written scheme of section 24.4 into a fast, overlapped implementation:

1. **At construction**, it broadcasts parameters and buffers from rank 0, so all replicas start identical, and groups parameters into **buckets** (default `bucket_cap_mb=25`) in roughly reverse order of use in the forward pass.
2. **During backward**, an autograd hook fires when each parameter's gradient is ready. When all gradients of a bucket are ready, DDP launches an **asynchronous all-reduce** of the bucket — while autograd keeps computing gradients of earlier layers. Communication thus overlaps with computation.
3. **Before the optimizer step**, it waits for all buckets and writes the averaged gradients into `param.grad`. The optimizer is ordinary and local.
4. **Buffers** (e.g. batch-norm running statistics) are broadcast from rank 0 at each forward by default (`broadcast_buffers=True`).

Options worth knowing: `find_unused_parameters=True` (needed when some parameters receive no gradient in some iterations — costs an extra graph traversal), `static_graph=True` (promise that the set of used parameters never changes, enabling optimizations), `gradient_as_bucket_view=True` (gradients are views into the communication buckets: saves memory and a copy), `device_ids=[local_rank]` for single-device-per-process GPU training, and communication hooks (`register_comm_hook`) to compress gradients (e.g. fp16/bf16 compression, PowerSGD).

DDP versus `nn.DataParallel`: `DataParallel` is single-process, multi-threaded, re-replicates the model every step and is limited by the Python GIL; it is not recommended for anything. Always use DDP (one process per device).

### 24.5.2 Data: `DistributedSampler`

Each rank must see a *different* part of the data. `DistributedSampler(dataset, num_replicas, rank, shuffle=True, seed=0)` partitions the indices: it shuffles with a seed shared by all ranks (so the permutations agree), pads to make the total divisible by the world size (repeating a few samples) unless `drop_last=True`, and gives rank $r$ every $p$-th index starting at $r$. Call **`sampler.set_epoch(epoch)`** at the start of every epoch; otherwise every epoch uses the same permutation.

### 24.5.3 A complete DDP training script

The example trains a small regression network with DDP on 2 ranks, using `DistributedSampler`, `set_epoch`, a rank-0 checkpoint, and an all-reduced validation metric. We then check that the DDP result matches a single process training on the same global batches.

```python
import os
import socket
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dataset():
    g = torch.Generator().manual_seed(0)
    X = torch.rand(256, 1, generator=g) * 6 - 3
    Y = torch.sin(X) + 0.05 * torch.randn(256, 1, generator=g)
    return TensorDataset(X, Y)


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))


def worker(rank, world_size, port, ckpt_path):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    model = DDP(make_model())                      # CPU: no device_ids
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ds = dataset()
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(ds, batch_size=16, sampler=sampler)      # 16 per rank = 32 global
    for epoch in range(20):
        sampler.set_epoch(epoch)                   # a new, shared permutation each epoch
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(model(xb), yb).backward()     # gradients all-reduced here
            opt.step()
    # validation: each rank evaluates its shard; combine sums with all_reduce
    with torch.no_grad():
        X, Y = ds.tensors
        idx = torch.arange(rank, len(ds), world_size)
        stats = torch.tensor([((model(X[idx]) - Y[idx]) ** 2).sum().item(), float(len(idx))])
    dist.all_reduce(stats)
    if rank == 0:
        torch.save({"model": model.module.state_dict(), "opt": opt.state_dict()}, ckpt_path)
        print(f"global validation MSE: {stats[0] / stats[1]:.5f} on {int(stats[1])} samples")
    dist.barrier()                                 # nobody proceeds before the checkpoint exists
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    same = all(torch.equal(a, b) for a, b in zip(sd["model"].values(), model.module.state_dict().values()))
    flags = [None] * world_size
    dist.all_gather_object(flags, same)
    if rank == 0:
        print("every rank's weights equal the checkpoint:", all(flags))
    dist.destroy_process_group()


def single_process_reference(world_size=2):
    """Replay the same global batches in one process."""
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ds = dataset()
    samplers = [DistributedSampler(ds, num_replicas=world_size, rank=r, shuffle=True, seed=0)
                for r in range(world_size)]
    for epoch in range(20):
        idx_lists = []
        for s in samplers:
            s.set_epoch(epoch)
            idx_lists.append(list(s))
        for start in range(0, len(idx_lists[0]), 16):
            # the global batch = the union of the ranks' local batches; mean over ranks of local means
            opt.zero_grad(set_to_none=True)
            loss = sum(nn.functional.mse_loss(model(ds.tensors[0][il[start:start + 16]]),
                                              ds.tensors[1][il[start:start + 16]]) for il in idx_lists) / world_size
            loss.backward()
            opt.step()
    return model


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.pt")
        mp.spawn(worker, args=(2, free_port(), path), nprocs=2, join=True)
        ddp_sd = torch.load(path, weights_only=True)["model"]
    ref = single_process_reference()
    diff = max((ddp_sd[k] - v).abs().max().item() for k, v in ref.state_dict().items())
    print(f"max |DDP - single-process replay| = {diff:.2e}")
```

**What you should see.** Rank 0 prints a global validation MSE of `0.01550` on all `256` samples (each rank evaluated half, and the sums were combined), every rank's weights equal the checkpoint (`True`), and the DDP weights match the single-process replay of the same global batches *exactly* (`0.00e+00`). With $p=2$ the average of two local means is computed in the same order in both cases; with more ranks or GPU kernels, expect rounding-level differences.

### 24.5.4 Gradient accumulation with `no_sync`

To simulate a larger global batch than memory allows, accumulate gradients over $k$ micro-batches before stepping ([Chapter 10](10-training-loop.md)). With DDP, a naive implementation all-reduces after *every* micro-batch — $k$ times more communication than needed. Inside `with model.no_sync():` DDP skips the all-reduce and just accumulates local gradients; the gradients of the next backward outside the context are all-reduced together with the accumulated ones.

```python
import contextlib
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    results = {}
    for use_no_sync in (False, True):
        torch.manual_seed(0)                          # same initial weights for both variants
        model = DDP(nn.Linear(10, 1))
        counter = {"n": 0}

        def count_hook(state, bucket):               # a communication hook that counts and all-reduces
            counter["n"] += 1
            t = bucket.buffer() / dist.get_world_size()
            return dist.all_reduce(t, async_op=True).get_future().then(lambda fut: fut.value()[0])

        model.register_comm_hook(None, count_hook)
        g = torch.Generator().manual_seed(rank)
        k = 4
        for micro in range(k):
            x, y = torch.randn(8, 10, generator=g), torch.randn(8, 1, generator=g)
            ctx = model.no_sync() if (use_no_sync and micro < k - 1) else contextlib.nullcontext()
            with ctx:
                (nn.functional.mse_loss(model(x), y) / k).backward()
        results[use_no_sync] = (counter["n"], model.module.weight.grad.clone())
    if rank == 0:
        print(f"bucket all-reduces without no_sync: {results[False][0]},  with no_sync: {results[True][0]}")
        print("same accumulated gradient:", torch.allclose(results[False][1], results[True][1], atol=1e-6))
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** `bucket all-reduces without no_sync: 4,  with no_sync: 1` and `same accumulated gradient: True`: identical gradients for a quarter of the communication (this tiny model has one bucket; a real model has one call per bucket per synchronized backward). The communication hook used for counting is a real DDP feature: replace the body with a compression scheme (cast to bf16 before the all-reduce, or PowerSGD from `torch.distributed.algorithms.ddp_comm_hooks`) to trade accuracy for bandwidth.

!!! warning "Pitfalls"
    - Forgetting `sampler.set_epoch(epoch)`: every epoch sees the same order.
    - Saving the checkpoint from every rank to the same file: race conditions and corrupted files. Save on rank 0; `barrier()` before others read it.
    - Saving `model.state_dict()` of the DDP wrapper: keys get a `module.` prefix. Save `model.module.state_dict()`.
    - Parameters that receive no gradient in some step without `find_unused_parameters=True`: DDP waits forever for their buckets (or raises an error at the next iteration).
    - Different ranks taking different control-flow paths that change the *order* of collectives (e.g. an `if rank == 0: evaluate()` that calls the DDP model's forward, which may broadcast buffers): hangs. Evaluate on the unwrapped `model.module`, or on every rank.
    - Batch normalization in DDP normalizes over the *local* batch only; on GPU use `nn.SyncBatchNorm.convert_sync_batchnorm(model)` to synchronize statistics (it requires CUDA tensors; on CPU it raises an error).
    - Learning-rate scaling: going from 1 to $p$ ranks multiplies the global batch by $p$; the learning rate often needs retuning (linear scaling with warm-up, Goyal et al., 2017).
## 24.6 Launching jobs: `torchrun`, multi-node and SLURM

### 24.6.1 `torchrun`

`mp.spawn` is convenient for notebooks and tests, but production jobs are launched with **`torchrun`** (the console entry point of `torch.distributed.run`). It starts `--nproc_per_node` copies of your script on each node and sets, for each process, the environment variables `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` (and others), so that the script simply calls `dist.init_process_group(backend)` with the default `env://` initialization. It also sets `OMP_NUM_THREADS=1` unless you set it yourself (section 23.3), restarts failed workers if asked (`--max-restarts`), and supports elastic membership.

```bash
# one node, 4 processes (e.g. 4 GPUs); --standalone runs a local rendezvous on a free port
torchrun --standalone --nproc_per_node=4 train.py --epochs 10

# two nodes with 8 GPUs each; run the same command on both nodes
torchrun --nnodes=2 --nproc_per_node=8 \
         --rdzv_backend=c10d --rdzv_endpoint=node001:29500 --rdzv_id=job42 \
         train.py

# elastic: between 1 and 4 nodes, restart up to 3 times on failure
torchrun --nnodes=1:4 --nproc_per_node=8 --max-restarts=3 \
         --rdzv_backend=c10d --rdzv_endpoint=node001:29500 --rdzv_id=job42 train.py
```

A training script written for `torchrun` looks like this (it reads its rank from the environment and picks its GPU from `LOCAL_RANK`):

```python
# no-check
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)                  # env:// reads RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT
    local_rank = int(os.environ["LOCAL_RANK"])
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    model = build_model().to(device)
    model = DDP(model, device_ids=[local_rank] if backend == "nccl" else None)
    ...                                               # sampler, loop, rank-0 checkpointing as in section 24.5
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

We can run `torchrun` from Python to see the environment it creates. The block writes a tiny script to a temporary directory and launches it with 2 processes:

```python
import os
import subprocess
import sys
import tempfile
import textwrap

script = textwrap.dedent('''
    import os, torch, torch.distributed as dist
    dist.init_process_group("gloo")                       # everything comes from the environment
    r, w = dist.get_rank(), dist.get_world_size()
    t = torch.tensor([float(r)]); dist.all_reduce(t)
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR")
    env = {k: os.environ.get(k) for k in keys}
    out = [None] * w
    dist.all_gather_object(out, env)
    if r == 0:
        for e in out:
            print(e)
        print("sum of ranks:", t.item())
    dist.destroy_process_group()
''')
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "hello_torchrun.py")
    with open(path, "w") as f:
        f.write(script)
    res = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                          "--nproc_per_node=2", path], capture_output=True, text=True, timeout=200)
    print("exit code:", res.returncode)
    print(res.stdout)
```

**What you should see.** `exit code: 0`, then one dictionary per process: `{'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '2', 'LOCAL_WORLD_SIZE': '2', 'MASTER_ADDR': 'localhost'}` and the same with rank 1, and `sum of ranks: 1.0`. The script itself never mentioned ranks, ports or addresses — `torchrun` provided them. (`--standalone` picks a free port, so `MASTER_PORT` differs between runs; it is omitted from the printout for that reason.)

### 24.6.2 Multi-node jobs under SLURM

On a SLURM cluster, the job script allocates nodes and starts one `torchrun` per node with `srun`; the first node of the allocation serves as the rendezvous endpoint. A generic template (adapt partition names, module loads and resource flags to your cluster's documentation):

```bash
#!/bin/bash
#SBATCH --job-name=ddp-train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # one torchrun launcher per node
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export OMP_NUM_THREADS=8              # cpus-per-task / processes per node
# export NCCL_DEBUG=INFO              # uncomment to debug NCCL setup

srun torchrun \
    --nnodes="$SLURM_NNODES" --nproc_per_node=4 \
    --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$SLURM_JOB_ID" \
    train.py --config configs/big.yaml
```

Alternatively, launch one task per GPU with `srun` (`--ntasks-per-node=4`) and map SLURM's variables (`SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`) to `RANK`, `LOCAL_RANK`, `WORLD_SIZE` yourself. Appendix [C](../appendices/c-gpu-cluster-setup.md) covers cluster environments in more detail.

!!! warning "Pitfalls"
    - Running `torchrun` with `--nproc_per_node=4` *and* `srun --ntasks-per-node=4`: you get 16 processes per node.
    - Nodes resolving `MASTER_ADDR` to different interfaces (e.g. a management network): set `NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME` to the fast interface.
    - Writing logs and checkpoints from every rank into the same file.
    - Forgetting that `LOCAL_RANK` (not `RANK`) selects the GPU on a multi-node job.

## 24.7 Sharded data parallelism: ZeRO and FSDP

### 24.7.1 The redundancy in DDP

In DDP every rank stores a full copy of the parameters, the gradients and the optimizer states: with Adam and mixed precision, about $16N$ bytes per rank ([Chapter 23](23-performance.md)). For $N=7\times10^9$ that is 104 GiB *per GPU*, no matter how many GPUs you add. **ZeRO** (Zero Redundancy Optimizer; Rajbhandari et al., 2020) removes the redundancy in three stages, with $p$ ranks:

| Stage | What is sharded | Memory per rank (mixed precision Adam, bytes) | Communication per step |
|---|---|---|---|
| DDP (no sharding) | nothing | $2N+2N+12N=16N$ | all-reduce of gradients ($\approx2\times$ model size) |
| ZeRO-1 | optimizer states | $2N+2N+12N/p$ | same as DDP |
| ZeRO-2 | + gradients | $2N+(2N+12N)/p$ | reduce-scatter + all-gather: same volume as all-reduce |
| ZeRO-3 / FSDP | + parameters | $16N/p$ (+ one layer's full parameters at a time) | about $1.5\times$ DDP: parameters all-gathered in forward *and* backward |

The key identity is all-reduce = reduce-scatter + all-gather: if each rank only needs to *update* its shard of the parameters, it only needs its shard of the reduced gradient (a reduce-scatter); after the update, an all-gather rebuilds the full parameters. ZeRO-1 and ZeRO-2 therefore cost no extra communication; ZeRO-3 adds an all-gather of parameters in the backward pass, because parameters are freed after use in the forward pass.

```python
def zero_bytes(N, p, stage):
    w, g, os_ = 2 * N, 2 * N, 12 * N            # bf16 weights, bf16 grads, fp32 master + Adam m, v
    if stage == 0:
        return w + g + os_
    if stage == 1:
        return w + g + os_ / p
    if stage == 2:
        return w + (g + os_) / p
    return (w + g + os_) / p

N = 7e9
for p in (8, 64, 512):
    row = "  ".join(f"stage {s}: {zero_bytes(N, p, s) / 2**30:7.1f} GiB" for s in range(4))
    print(f"p = {p:3d} | {row}")
```

**What you should see.** For a 7B model with mixed-precision Adam, the per-rank model state is `104.3 GiB` with no sharding for every $p$; ZeRO-1 gives `35.9`, `27.3` and `26.2 GiB` for $p=8$, 64 and 512 (the $4N$ bytes of 16-bit weights and gradients remain); ZeRO-2 gives `24.4`, `14.5` and `13.2 GiB` (the replicated 16-bit weights, $2N$ = 13 GiB, remain); ZeRO-3 gives `13.0`, `1.6` and `0.2 GiB`, falling as $1/p$.

### 24.7.2 ZeRO-1 in PyTorch: `ZeroRedundancyOptimizer`

`torch.distributed.optim.ZeroRedundancyOptimizer` wraps any optimizer class and assigns each parameter to one rank (balancing sizes); each rank keeps optimizer state only for its parameters, updates them, and broadcasts the updated parameters to the others. Used together with DDP, it gives ZeRO-1. We check that it reproduces plain Adam while each rank holds roughly half of the optimizer state.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel as DDP


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def batches(rank):
    g = torch.Generator().manual_seed(100 + rank)
    return [(torch.randn(16, 32, generator=g), torch.randn(16, 1, generator=g)) for _ in range(5)]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    results = {}
    for use_zero in (False, True):
        model = DDP(make_model())
        if use_zero:
            opt = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.Adam, lr=1e-3)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for x, y in batches(rank):
            opt.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            opt.step()
        inner = opt.optim if use_zero else opt          # the local optimizer that holds state
        state_numel = sum(v.numel() for st in inner.state.values() for v in st.values()
                          if torch.is_tensor(v) and v.dim() > 0)
        results[use_zero] = ([p.detach().clone() for p in model.parameters()], state_numel)
    diff = max((a - b).abs().max().item() for a, b in zip(results[False][0], results[True][0]))
    info = [None] * world_size
    dist.all_gather_object(info, (results[False][1], results[True][1]))
    if rank == 0:
        n_params = sum(p.numel() for p in make_model().parameters())
        print(f"parameters: {n_params}; Adam state elements = 2 x parameters = {2 * n_params}")
        for r, (full, zero) in enumerate(info):
            print(f"rank {r}: Adam state elements without ZeRO {full}, with ZeRO-1 {zero}")
        print(f"max |ZeRO-1 - Adam| after 5 steps: {diff:.2e}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** The model has `6337` parameters, so plain Adam keeps `12674` state elements on *each* rank. With ZeRO-1, rank 0 keeps `8192` and rank 1 `4482` — together exactly 12674, i.e. each state element lives on one rank only. The split is uneven because whole parameter tensors are assigned to ranks (the $64\times64$ weight alone accounts for 8192 state elements). After 5 steps the parameters equal plain data-parallel Adam exactly (`0.00e+00`).

### 24.7.3 FSDP: fully sharded data parallel

**FSDP** (Zhao et al., 2023) implements ZeRO-3 natively in PyTorch. The model is divided into **units** (typically one transformer block each); each unit's parameters are flattened and sharded across ranks. During the forward pass, FSDP **all-gathers** a unit's full parameters just before the unit runs and frees them right after ("reshard after forward"); during the backward pass it all-gathers them again, computes gradients, and **reduce-scatters** the gradients so that each rank keeps only its shard. The optimizer then updates only local shards. Prefetching the next unit's all-gather overlaps communication with computation.

PyTorch has two APIs:

- **FSDP2**, `torch.distributed.fsdp.fully_shard(module)` (current): applied per submodule and then to the root; parameters become **`DTensor`s** sharded along dimension 0 (`Shard(0)` placement), so each rank's `param.to_local()` is its shard and `param.full_tensor()` gathers the whole. Options: `mesh` (a `DeviceMesh`, enabling HSDP — sharding within a node and replication across nodes), `reshard_after_forward`, `mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)`, `offload_policy=CPUOffloadPolicy()`.
- **FSDP1**, the `FullyShardedDataParallel` wrapper class (legacy): flattens parameters into a single `FlatParameter` per unit; configured with `auto_wrap_policy`, `sharding_strategy` (`FULL_SHARD`, `SHARD_GRAD_OP` = ZeRO-2, `NO_SHARD` = DDP, `HYBRID_SHARD`), `MixedPrecision`, `CPUOffload`. In recent versions it requires an accelerator.

FSDP2 runs on CPU with gloo, so we can watch it work and check it against single-process training on the concatenated batches:

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import fully_shard


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))


def data(rank):
    g = torch.Generator().manual_seed(rank)
    return torch.randn(8, 4, generator=g), torch.randn(8, 2, generator=g)


def worker(rank, world_size, port, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    model = make_model()
    fully_shard(model[0])                 # each Linear is an FSDP unit...
    fully_shard(model[2])
    fully_shard(model)                    # ...and the root collects the rest
    w = model[0].weight
    shard_info = (type(w).__name__, str(w.placements), tuple(w.to_local().shape), tuple(w.shape))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x, y = data(rank)
    for _ in range(3):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()   # all-gather params, reduce-scatter grads
        opt.step()                                        # updates local shards only
    full = {k: v.full_tensor().tolist() for k, v in model.state_dict().items()}   # gather for comparison
    infos = [None] * world_size
    dist.all_gather_object(infos, shard_info)
    if rank == 0:
        for r, inf in enumerate(infos):
            print(f"rank {r}: {inf[0]} placements={inf[1]} local shard {inf[2]} of global {inf[3]}")
        q.put(full)
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), q), nprocs=2, join=True)
    fsdp_sd = {k: torch.tensor(v) for k, v in q.get().items()}
    # single process: same init, the two ranks' batches concatenated (mean loss over 16 samples)
    ref = make_model()
    opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
    X = torch.cat([data(0)[0], data(1)[0]]); Y = torch.cat([data(0)[1], data(1)[1]])
    for _ in range(3):
        opt.zero_grad()
        nn.functional.mse_loss(ref(X), Y).backward()
        opt.step()
    diff = max((fsdp_sd[k] - v).abs().max().item() for k, v in ref.state_dict().items())
    print(f"max |FSDP2 (2 ranks) - single process| = {diff:.2e}")
```

**What you should see.** Both ranks report `DTensor placements=(Shard(dim=0),) local shard (4, 4) of global (8, 4)`: each holds half the rows of the first weight. After 3 Adam steps the gathered FSDP2 parameters match single-process training on the 16 concatenated samples to `2.98e-08`. The same mathematics as DDP, with each rank holding half of every parameter, gradient and Adam state. In real use you apply `fully_shard` to each transformer block (`for block in model.layers: fully_shard(block)`) and then to the root.

!!! warning "Pitfalls"
    - Sharding only the root module: the whole model becomes one unit, so all parameters are gathered at once — no memory saving during forward/backward. Shard per block.
    - Calling `model.state_dict()` and saving it with `torch.save` from rank 0: with FSDP2 the values are `DTensor` shards. Use distributed checkpointing (section 24.10) or gather explicitly (`full_tensor()`, or the `torch.distributed.checkpoint.state_dict` helpers with full state-dict options).
    - Creating the optimizer *before* `fully_shard`: it then holds references to the unsharded parameters.
    - Using parameter tying (shared embeddings) across different FSDP units without care: tied parameters must live in the same unit.

## 24.8 Tensor parallelism

### 24.8.1 Megatron-style MLP by hand

Tensor parallelism (Shoeybi et al., 2019, "Megatron-LM") splits individual weight matrices. For a transformer MLP $Y=\mathrm{GeLU}(XA)B$:

- **Column-parallel first layer.** Split $A=[A_1,A_2]$ by columns (output features). Rank $r$ computes $H_r=\mathrm{GeLU}(XA_r)$ — the nonlinearity is elementwise, so it can be applied to each column block independently. No communication.
- **Row-parallel second layer.** Split $B=\begin{bmatrix}B_1\\B_2\end{bmatrix}$ by rows (input features). Rank $r$ computes the partial product $H_rB_r$, and $Y=\sum_rH_rB_r$ requires **one all-reduce**.

So a whole MLP costs one all-reduce in the forward pass (and one in the backward pass, for the gradient with respect to $X$). Attention is parallelized the same way, splitting heads across ranks. Because these all-reduces sit on the critical path of every layer, tensor parallelism needs very fast links and is normally confined to a node.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class AllReduceSum(torch.autograd.Function):
    """Forward: all-reduce partial outputs. Backward: the gradient is already replicated -> identity."""
    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x)
        return x
    @staticmethod
    def backward(ctx, g):
        return g


class CopyToParallel(torch.autograd.Function):
    """Forward: identity (X is replicated). Backward: sum the partial input-gradients of all ranks."""
    @staticmethod
    def forward(ctx, x):
        return x
    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g)
        return g


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(0)                                   # identical full weights on every rank
    d, h = 6, 8
    A, B = torch.randn(d, h), torch.randn(h, d)
    X = torch.randn(4, d, requires_grad=True)
    # reference on the full matrices
    A_ref, B_ref = A.clone().requires_grad_(), B.clone().requires_grad_()
    Y_ref = F.gelu(X @ A_ref) @ B_ref
    Y_ref.pow(2).sum().backward()
    gX_ref = X.grad.clone(); X.grad = None
    # tensor-parallel shards
    cols = slice(rank * h // world_size, (rank + 1) * h // world_size)
    A_r = A[:, cols].clone().requires_grad_()              # column shard of A
    B_r = B[cols, :].clone().requires_grad_()              # matching row shard of B
    Xp = CopyToParallel.apply(X)
    Y = AllReduceSum.apply(F.gelu(Xp @ A_r) @ B_r)         # one all-reduce in forward
    Y.pow(2).sum().backward()                              # one all-reduce in backward (for dX)
    ok = (torch.allclose(Y, Y_ref, atol=1e-5),
          torch.allclose(A_r.grad, A_ref.grad[:, cols], atol=1e-5),
          torch.allclose(B_r.grad, B_ref.grad[cols, :], atol=1e-5),
          torch.allclose(X.grad, gX_ref, atol=1e-5))
    res = [None] * world_size
    dist.all_gather_object(res, ok)
    if rank == 0:
        for r, o in enumerate(res):
            print(f"rank {r}: output {o[0]}, grad A shard {o[1]}, grad B shard {o[2]}, grad X {o[3]}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** Both ranks print `output True, grad A shard True, grad B shard True, grad X True`: the sharded computation reproduces the full MLP's output, the gradients of each rank's weight shards, and the full input gradient. The two small `autograd.Function`s are Megatron's "f" and "g" operators: conjugate pairs (identity forward / all-reduce backward, and all-reduce forward / identity backward). Getting their backward right is the whole difficulty; without `CopyToParallel`, the input gradient on each rank would contain only its own partial contribution.

### 24.8.2 `DeviceMesh`, `DTensor` and `parallelize_module`

PyTorch expresses all of this declaratively. A **`DeviceMesh`** is an $n$-dimensional array of ranks (e.g. `(dp=4, tp=8)` for 32 GPUs); a **`DTensor`** is a tensor distributed over a mesh with a *placement* per mesh dimension: `Shard(dim)`, `Replicate()` or `Partial()` (pending reduction). `parallelize_module` applies plans like `ColwiseParallel` and `RowwiseParallel` to submodules, replacing their weights by sharded DTensors and inserting the right collectives:

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    ref = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    ref.load_state_dict(mlp.state_dict())
    parallelize_module(mlp, mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})
    x = torch.randn(2, 4, generator=torch.Generator().manual_seed(5))
    y = mlp(x)
    y = y.wait() if hasattr(y, "wait") else y        # the output may be an async collective result
    info = (type(mlp[0].weight).__name__, str(mlp[0].weight.placements), tuple(mlp[0].weight.to_local().shape),
            str(mlp[2].weight.placements), tuple(mlp[2].weight.to_local().shape),
            torch.allclose(y, ref(x), atol=1e-6))
    res = [None] * world_size
    dist.all_gather_object(res, info)
    if rank == 0:
        print("mesh:", mesh)
        for r, i in enumerate(res):
            print(f"rank {r}: {i[0]}  layer0 {i[1]} local {i[2]}  layer2 {i[3]} local {i[4]}  matches: {i[5]}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** The mesh prints as `DeviceMesh((tp=2), 'cpu', stride=(1,))`; on both ranks the first layer's weight is a `DTensor` with placement `(Shard(dim=0),)` and the second layer's with `(Shard(dim=1),)`, each with a local `(4, 4)` shard of an `(8, 4)` or `(4, 8)` weight, and the output matches the unsharded reference (`True`). `nn.Linear` stores its weight as `(out_features, in_features)`, so "column-wise" (splitting output features) shards weight dimension 0, and "row-wise" (splitting input features) shards dimension 1.

**Sequence parallelism** (Korthikanti et al., 2022) extends tensor parallelism to the layer norms and dropouts between the parallel regions by sharding activations along the sequence dimension, replacing each all-reduce by a reduce-scatter/all-gather pair (same communication, less activation memory). **Context parallelism** (ring attention) shards long sequences across ranks and passes key/value blocks around a ring. Combining a 2-D mesh `("dp", "tp")` with `fully_shard(..., mesh=mesh["dp"])` and `parallelize_module(..., mesh["tp"], ...)` gives FSDP + TP ("2D parallelism").

## 24.9 Pipeline parallelism

### 24.9.1 Stages, micro-batches and the bubble

Pipeline parallelism places consecutive groups of layers (**stages**) on different devices and passes activations forward and gradients backward between neighbours with point-to-point messages. Naively, only one stage works at a time. **GPipe** (Huang et al., 2019) splits each batch into $m$ **micro-batches** and streams them through the stages, so that stage $s$ works on micro-batch $j$ while stage $s+1$ works on micro-batch $j-1$. With $p$ stages, the idle fraction ("bubble") of a GPipe schedule is

$$
\text{bubble}=\frac{p-1}{m+p-1},
$$

so many micro-batches ($m\gg p$) are needed for efficiency. GPipe runs all forwards and then all backwards, storing activations of all $m$ micro-batches. **1F1B** (PipeDream-Flush, Narayanan et al., 2021) interleaves one forward and one backward per step after a warm-up, limiting stored activations to $p$ micro-batches with the same bubble; **interleaved 1F1B** gives each device several non-consecutive stages and reduces the bubble by that factor; **zero-bubble** schedules split the backward into input- and weight-gradient parts to fill the remaining gaps.

```python
for p in (2, 4, 8):
    print(f"p = {p}: " + "  ".join(f"m={m:2d} bubble {(p - 1) / (m + p - 1):.2f}" for m in (1, 4, 16, 64)))
```

**What you should see.** For $p=2$ the bubble falls from `0.50` with one micro-batch to `0.20`, `0.06` and `0.02` with 4, 16 and 64; for $p=8$ it is `0.88`, `0.64`, `0.30` and `0.10`: deeper pipelines need proportionally more micro-batches.

### 24.9.2 A two-stage GPipe pipeline by hand

Rank 0 holds the first half of an MLP and rank 1 the second half. For each micro-batch, rank 0 runs its stage and sends the activation; rank 1 receives it as a leaf tensor with `requires_grad=True`, finishes the forward pass and computes the loss. In the backward phase rank 1 calls `backward()`, sends the gradient of its input leaf back, and rank 0 calls `backward(received_grad)` on its stored output. Gradients accumulate over micro-batches. We check every parameter gradient against the unsplit model.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def full_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))


def worker(rank, world_size, port, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    model = full_model()
    stage = model[:2] if rank == 0 else model[2:]          # rank 0: layers 0-1, rank 1: layers 2-4
    g = torch.Generator().manual_seed(7)
    X, Y = torch.randn(12, 6, generator=g), torch.randn(12, 1, generator=g)
    m = 4                                                   # micro-batches
    xs, ys = X.chunk(m), Y.chunk(m)
    saved = []
    # forward phase (all micro-batches)
    for j in range(m):
        if rank == 0:
            out = stage(xs[j])
            dist.send(out.detach(), dst=1)
            saved.append(out)
        else:
            inp = torch.empty(xs[j].shape[0], 16)
            dist.recv(inp, src=0)
            inp.requires_grad_()
            loss = nn.functional.mse_loss(stage(inp), ys[j], reduction="sum") / len(X)
            saved.append((inp, loss))
    # backward phase (reverse order of micro-batches)
    for j in reversed(range(m)):
        if rank == 1:
            inp, loss = saved[j]
            loss.backward()
            dist.send(inp.grad, dst=0)
        else:
            grad = torch.empty_like(saved[j])
            dist.recv(grad, src=1)
            saved[j].backward(grad)
    grads = {name: p.grad.tolist() for name, p in stage.named_parameters()}
    allg = [None] * world_size
    dist.all_gather_object(allg, grads)
    if rank == 0:
        q.put(allg)
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), q), nprocs=2, join=True)
    g0, g1 = q.get()
    ref = full_model()
    g = torch.Generator().manual_seed(7)
    X, Y = torch.randn(12, 6, generator=g), torch.randn(12, 1, generator=g)
    nn.functional.mse_loss(ref(X), Y).backward()
    worst = 0.0
    for name, p in ref.named_parameters():
        stage_grads = g0 if int(name.split(".")[0]) < 2 else g1     # slicing a Sequential keeps the names
        worst = max(worst, (torch.tensor(stage_grads[name]) - p.grad).abs().max().item())
    print(f"stage 0 holds {len(g0)} tensors, stage 1 holds {len(g1)}; "
          f"max |pipeline grad - full-model grad| = {worst:.2e}")
```

**What you should see.** `stage 0 holds 2 tensors, stage 1 holds 4; max |pipeline grad - full-model grad| = 8.94e-08`: rank 0 owns the first linear layer (weight and bias) and rank 1 the other two, and every gradient matches the unsplit model up to rounding. Note the loss scaling: each micro-batch's loss is a *sum* divided by the full batch size, so the accumulated gradient equals the gradient of the full-batch mean.

PyTorch's `torch.distributed.pipelining` package automates this: it can split a model at given points (`pipeline(..., split_spec={...: SplitPoint.BEGINNING})`) or take manually built `PipelineStage`s, and provides schedules (`ScheduleGPipe`, `Schedule1F1B`, `ScheduleInterleaved1F1B`, ...):

```python
# no-check
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

stage_module = model[:2] if rank == 0 else model[2:]
stage = PipelineStage(stage_module, stage_index=rank, num_stages=world_size, device=device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
if rank == 0:
    schedule.step(x)                     # first stage feeds inputs
else:
    losses = []
    out = schedule.step(target=y, losses=losses)   # last stage receives targets and returns outputs
```

## 24.10 Checkpointing, fault tolerance and debugging

### 24.10.1 Distributed checkpointing

With DDP, all ranks hold the same weights and saving from rank 0 suffices (section 24.5). With FSDP or tensor parallelism, each rank holds different shards. **`torch.distributed.checkpoint`** (DCP) saves each rank's shards in parallel to a directory (one file per rank plus metadata) and can load them back *with a different world size or parallelism layout* (resharding at load time). `dcp.save` and `dcp.load` are collectives: every rank calls them.

```python
import os
import socket
import tempfile
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import fully_shard


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    fully_shard(model[0]); fully_shard(model[2]); fully_shard(model)
    return model


def worker(rank, world_size, port, ckpt_dir):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    model = build()
    with torch.no_grad():
        for p in model.parameters():
            p.to_local().add_(1.0 + rank)               # make the state distinctive
    before = {k: v.full_tensor().clone() for k, v in model.state_dict().items()}
    dcp.save({"model": model.state_dict()}, checkpoint_id=ckpt_dir)
    fresh = build()                                      # a new model with the original init
    state = {"model": fresh.state_dict()}
    dcp.load(state, checkpoint_id=ckpt_dir)              # loads in place into the sharded tensors
    fresh.load_state_dict(state["model"])
    after = {k: v.full_tensor() for k, v in fresh.state_dict().items()}
    ok = all(torch.equal(before[k], after[k]) for k in before)
    oks = [None] * world_size
    dist.all_gather_object(oks, ok)
    if rank == 0:
        print("files:", sorted(os.listdir(ckpt_dir)))
        print("restored state equals saved state on every rank:", all(oks))
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(worker, args=(2, free_port(), d), nprocs=2, join=True)
```

**What you should see.** Rank 0 lists the checkpoint directory — `['.metadata', '__0_0.distcp', '__1_0.distcp']`, one data file per rank plus metadata — and reports `restored state equals saved state on every rank: True`.

For long jobs, checkpoint regularly (time-based), keep the last few checkpoints, save optimizer state, scheduler state, data-loader position and RNG states (per rank), and use asynchronous saving (`dcp.async_save`) so training continues while files are written. Elastic `torchrun` restarts the workers after a failure; the script must then resume from the latest checkpoint.

### 24.10.2 Debugging hangs and errors

Distributed bugs usually show up as **hangs**: some rank waits in a collective that another rank never calls. Systematic tools:

| Tool | What it does |
|---|---|
| `TORCH_DISTRIBUTED_DEBUG=DETAIL` | checks that all ranks call collectives with consistent op types and shapes; reports DDP unused parameters |
| `NCCL_DEBUG=INFO` | NCCL setup, topology and errors |
| `init_process_group(..., timeout=timedelta(minutes=10))` | turns hangs into errors after a timeout (the default is 10 minutes for NCCL in recent versions) |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, flight recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE`) | abort on NCCL errors; dump the last collectives of each rank to see which one is stuck |
| `dist.monitored_barrier()` (gloo) | a barrier that reports *which* ranks failed to arrive |
| `py-spy dump --pid <pid>` | stack trace of a hanging Python process |

The classic hang patterns: a collective inside `if rank == 0:` (e.g. evaluating through the DDP wrapper or logging with an all-reduce on one rank only); ranks with different numbers of batches (an uneven last epoch — use `drop_last=True` or the DDP `join` context manager); different model architectures or parameter orders on different ranks; and an exception on one rank while the others wait in the next collective. Make every rank execute the same sequence of collectives, and fail fast.

```python
import datetime
import os
import socket
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size,
                            timeout=datetime.timedelta(seconds=60))
    # Rank 1 "forgets" to reach the barrier (as if stuck in a rank-dependent branch).
    if rank == 0:
        try:
            dist.monitored_barrier(timeout=datetime.timedelta(seconds=3))
            print("rank 0: barrier passed")
        except RuntimeError as e:
            first = str(e).splitlines()[0]
            print("rank 0 caught:", first[:90])
    else:
        time.sleep(6)                     # rank 1 is "busy elsewhere" and never calls the barrier
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

**What you should see.** `rank 0 caught: [Rank 0]: Rank 1 failed to pass monitoredBarrier in 3000 ms` — the error names the missing rank. With a plain `dist.barrier()` rank 0 would simply block until the global timeout, without saying who is missing.
## 24.11 Worked examples

### Worked example 24.1 — ZeRO-2 by hand: reduce-scatter, sharded Adam, all-gather

We implement the core of ZeRO-2 for a small model with nothing but collectives, and check it against ordinary data-parallel Adam:

1. Flatten all parameters into one vector $\theta\in\mathbb R^{N}$ (padded so that $p$ divides $N$); rank $r$ **owns** the slice $\theta^{(r)}$.
2. After `backward()`, flatten the local gradients and **reduce-scatter** them (with averaging): rank $r$ receives only $\bar g^{(r)}$, the averaged gradient of its own slice.
3. Run Adam **only on the owned slice**, with Adam moments of size $N/p$.
4. **All-gather** the updated slices so that every rank has the full parameters for the next forward pass.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 3))


def local_batch(rank, step):
    g = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randn(10, 8, generator=g), torch.randn(10, 3, generator=g)


def worker(rank, p, port, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=p)
    lr, b1, b2, eps = 1e-2, 0.9, 0.999, 1e-8
    # --- ZeRO-2 model ---
    model = make_model()
    params = list(model.parameters())
    N = sum(x.numel() for x in params)
    Np = (N + p - 1) // p * p                               # padded length
    shard = slice(rank * Np // p, (rank + 1) * Np // p)
    flat = torch.zeros(Np); flat[:N] = parameters_to_vector(params).detach()
    m = torch.zeros(Np // p); v = torch.zeros(Np // p)      # Adam state for the owned slice only
    # --- reference: plain data parallel Adam ---
    ref = make_model()
    ref_opt = torch.optim.Adam(ref.parameters(), lr=lr, betas=(b1, b2), eps=eps)
    for step in range(1, 6):
        x, y = local_batch(rank, step)
        # ZeRO-2 step
        for prm in params:
            prm.grad = None
        nn.functional.mse_loss(model(x), y).backward()
        g = torch.zeros(Np); g[:N] = parameters_to_vector([prm.grad for prm in params])
        g_shard = torch.empty(Np // p)
        dist.reduce_scatter_tensor(g_shard, g, op=dist.ReduceOp.SUM)
        g_shard /= p                                          # average
        m.mul_(b1).add_(g_shard, alpha=1 - b1)
        v.mul_(b2).addcmul_(g_shard, g_shard, value=1 - b2)
        mhat, vhat = m / (1 - b1**step), v / (1 - b2**step)
        new_shard = flat[shard] - lr * mhat / (vhat.sqrt() + eps)
        dist.all_gather_into_tensor(flat, new_shard)          # rebuild full parameters
        vector_to_parameters(flat[:N], params)
        # reference step: all-reduce average then Adam
        ref_opt.zero_grad()
        nn.functional.mse_loss(ref(x), y).backward()
        for prm in ref.parameters():
            dist.all_reduce(prm.grad); prm.grad /= p
        ref_opt.step()
    diff = (parameters_to_vector(params) - parameters_to_vector(ref.parameters())).abs().max().item()
    if rank == 0:
        q.put((N, Np // p, diff))
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), q), nprocs=2, join=True)
    N, per_rank, diff = q.get()
    print(f"parameters N = {N}; Adam state per rank = 2 x {per_rank} instead of 2 x {N}")
    print(f"max |ZeRO-2 by hand - data-parallel Adam| after 5 steps = {diff:.2e}")
```

**What you should see.** `parameters N = 195; Adam state per rank = 2 x 98 instead of 2 x 195` (195 is padded to 196 so that it splits evenly), and the hand-written ZeRO-2 matches data-parallel Adam to `2.98e-08` after 5 steps. Communication per step is one reduce-scatter plus one all-gather — the same volume as one all-reduce — yet each rank stores only half of the gradients' reduced result and half of the optimizer state. ZeRO-3/FSDP goes one step further and also frees the non-owned parameter slices between uses, re-gathering them layer by layer.

### Worked example 24.2 — Measuring latency and bandwidth of a backend

The $\alpha$–$\beta$ model is only useful with numbers. We time `all_reduce` for message sizes from 4 bytes to 4 MB on 2 gloo processes and fit $T(n)=a+bn$ by least squares; for 2 ranks the ring model gives $a\approx2\alpha$ and $b\approx\beta$ (each rank sends $n/2$ bytes twice).

```python
import os
import socket
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    sizes = [1, 256, 4096, 65536, 1048576]                    # float32 elements
    times = []
    for n in sizes:
        t = torch.ones(n)
        for _ in range(3):
            dist.all_reduce(t)                                # warm-up
        dist.barrier()
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            dist.all_reduce(t)
        times.append((time.perf_counter() - t0) / reps)
    tt = torch.tensor(times)
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)                 # the slowest rank defines the time
    if rank == 0:
        q.put((sizes, tt.tolist()))
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), q), nprocs=2, join=True)
    sizes, times = q.get()
    nbytes = torch.tensor([4.0 * n for n in sizes], dtype=torch.float64)
    T = torch.tensor(times, dtype=torch.float64)
    A = torch.stack([torch.ones_like(nbytes), nbytes], 1)
    a, b = torch.linalg.lstsq(A, T[:, None]).solution.flatten().tolist()
    for n, t in zip(nbytes.tolist(), times):
        print(f"{int(n):>9d} bytes: {t * 1e6:9.1f} us   algorithm bandwidth {n / t / 1e9:6.3f} GB/s")
    print(f"fit: latency term a = {a * 1e6:.1f} us, effective bandwidth 1/b = {1 / b / 1e9:.2f} GB/s")
```

**What you should see.** On our heavily loaded shared machine, small messages (4 B to 16 KB) took about 0.6–1.0 ms each — far above the tens of microseconds gloo achieves on an idle machine, because both processes had to be scheduled on busy cores — and a 4 MB message took `12425.4 us` (`0.338 GB/s` algorithm bandwidth). The least-squares fit gives a latency term of about `1236 us` and an effective bandwidth of `0.37 GB/s`. Run it on an idle machine and both numbers improve by an order of magnitude; the shape of the curve does not change. Small messages cost the latency, large messages approach a bandwidth limit — the two regimes of section 24.1.3. On a GPU cluster, run `nccl-tests` (`all_reduce_perf`) for the same curve and compare its "bus bandwidth" with the hardware specification of your interconnect.

### Worked example 24.3 — What `DistributedSampler` really does with uneven data

A `DistributedSampler` can be inspected without any process group: pass `num_replicas` and `rank` explicitly. With 10 samples and 3 replicas, it must give each rank the same number of indices (otherwise the ranks would run different numbers of steps and hang in DDP's collectives).

```python
import torch
from torch.utils.data import DistributedSampler

data = list(range(10))
for drop_last in (False, True):
    print(f"drop_last={drop_last}")
    for r in range(3):
        s = DistributedSampler(data, num_replicas=3, rank=r, shuffle=False, drop_last=drop_last)
        print(f"  rank {r}: {list(s)}")
print("shuffle=True, epoch 0 vs epoch 1 (rank 0):")
s = DistributedSampler(data, num_replicas=3, rank=0, shuffle=True, seed=0)
for epoch in (0, 1):
    s.set_epoch(epoch)
    print(f"  epoch {epoch}: {list(s)}")
s2 = DistributedSampler(data, num_replicas=3, rank=0, shuffle=True, seed=0)
print("  without set_epoch, a new sampler repeats epoch 0:", list(s2))
```

**What you should see.** Without `drop_last`, rank 0 gets `[0, 3, 6, 9]`, rank 1 `[1, 4, 7, 0]` and rank 2 `[2, 5, 8, 1]`: the 10 indices were padded to 12 by repeating `0` and `1`. With `drop_last=True` each rank gets 3 indices and sample 9 is never used. With shuffling, rank 0 sees `[4, 5, 0, 2]` in epoch 0 and `[5, 2, 9, 4]` in epoch 1; a sampler on which `set_epoch` is never called repeats `[4, 5, 0, 2]` forever. Padding means a few samples are seen twice per epoch (harmless for training, but it biases evaluation metrics: evaluate with `drop_last`-free, non-padded splits or deduplicate). `drop_last=True` discards the tail instead.

## 24.12 Exercises with full solutions

**Exercise 24.1 ★ (ring all-reduce time).** With $\alpha=10\,\mu$s, link bandwidth 50 GB/s and $p=16$, how long does a ring all-reduce of 2 GB take? What fraction is latency?

<details markdown="1"><summary>Solution</summary>

$T=2(p-1)\alpha+2\frac{p-1}{p}n\beta=30\times10^{-5}+1.875\times2\cdot10^9/(5\cdot10^{10})$.

```python
alpha, bw, p, n = 10e-6, 50e9, 16, 2e9
lat = 2 * (p - 1) * alpha
band = 2 * (p - 1) / p * n / bw
print(f"total {lat + band:.4f} s, latency {lat * 1e3:.2f} ms ({lat / (lat + band):.2%})")
```

Output: `total 0.0753 s, latency 0.30 ms (0.40%)`. For large messages the bandwidth term dominates completely; that is why bucketing (fewer, larger messages) matters only for the latency part.

</details>

**Exercise 24.2 ★ (sampler arithmetic).** For a dataset of 1000 samples, 8 ranks and per-rank batch size 16, how many optimizer steps does one epoch take with `drop_last=False` in the sampler and the default `DataLoader`? What is the global batch size?

<details markdown="1"><summary>Solution</summary>

Each rank gets $\lceil1000/8\rceil=125$ indices (the sampler pads 1000 to 1000, already divisible), so $\lceil125/16\rceil=8$ batches per rank: 7 full ones and one of 13. Global batch $8\times16=128$.

```python
import math
from torch.utils.data import DistributedSampler
s = DistributedSampler(range(1000), num_replicas=8, rank=0, shuffle=False)
per_rank = len(s)
print(per_rank, math.ceil(per_rank / 16), "steps; global batch", 8 * 16)
```

Output: `125 8 steps; global batch 128`. The last step has a smaller global batch ($8\times13$); use `drop_last=True` in the `DataLoader` if every step must have the same batch size.

</details>

**Exercise 24.3 ★ (bubble budget).** With $p=8$ pipeline stages, how many micro-batches are needed for a GPipe bubble below 10%? Below 5%?

<details markdown="1"><summary>Solution</summary>

$(p-1)/(m+p-1)<\varepsilon\iff m>(p-1)(1/\varepsilon-1)$.

```python
p = 8
for eps in (0.10, 0.05):
    m = next(m for m in range(1, 10000) if (p - 1) / (m + p - 1) < eps)
    print(f"bubble < {eps:.0%}: m >= {m}")
```

Output: `bubble < 10%: m >= 64` and `bubble < 5%: m >= 134`. With a fixed global batch, many micro-batches mean small micro-batches, which hurts per-kernel efficiency — the tension that interleaved and zero-bubble schedules address.

</details>

**Exercise 24.4 ★★ (all-gather from all-reduce).** Implement `all_gather` using only `all_reduce`: each rank writes its tensor into its slot of a zero buffer and all-reduces with SUM. Verify against `all_gather_into_tensor`. What does it cost compared with a real all-gather?

<details markdown="1"><summary>Solution</summary>

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gather_by_allreduce(x):
    r, p = dist.get_rank(), dist.get_world_size()
    buf = torch.zeros(p * x.numel())
    buf[r * x.numel():(r + 1) * x.numel()] = x
    dist.all_reduce(buf)
    return buf


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    x = torch.arange(3.0) + 100 * rank
    mine = gather_by_allreduce(x)
    ref = torch.empty(world_size * 3)
    dist.all_gather_into_tensor(ref, x)
    if rank == 0:
        print(mine.tolist(), torch.equal(mine, ref))
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

Output: `[0.0, 1.0, 2.0, 100.0, 101.0, 102.0] True`. The trick works because all other ranks contribute zeros to each slot. Its cost: a ring all-reduce of the $pn$-element buffer sends $2(p-1)n$ elements per rank, whereas a ring all-gather of $p$ slots of $n$ elements sends $(p-1)n$ — the all-reduce version costs twice as much communication (it is a reduce-scatter of mostly zeros followed by an all-gather), plus a pointless summation.

</details>

**Exercise 24.5 ★★ (reduce-scatter = slice of all-reduce).** Verify on 2 ranks that `reduce_scatter_tensor` equals the corresponding slice of `all_reduce`, and that `all_gather` of the reduce-scatter result reproduces the all-reduce.

<details markdown="1"><summary>Solution</summary>

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(8, generator=g)
    full = x.clone(); dist.all_reduce(full)
    part = torch.empty(8 // world_size); dist.reduce_scatter_tensor(part, x)
    rebuilt = torch.empty(8); dist.all_gather_into_tensor(rebuilt, part)
    checks = (torch.allclose(part, full.chunk(world_size)[rank]), torch.allclose(rebuilt, full))
    out = [None] * world_size
    dist.all_gather_object(out, checks)
    if rank == 0:
        print("rank results (slice ok, rebuilt ok):", out)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

Output: `rank results (slice ok, rebuilt ok): [(True, True), (True, True)]` — the identity all-reduce = reduce-scatter + all-gather that ZeRO and FSDP are built on.

</details>

**Exercise 24.6 ★★ (ring all-reduce with 4 ranks).** Run the `ring_all_reduce` function of section 24.4.2 with 4 processes and a buffer of 1000 elements. Also count how many elements each rank sends and compare with $2(p-1)n/p$.

<details markdown="1"><summary>Solution</summary>

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ring_all_reduce(t):
    rank, p = dist.get_rank(), dist.get_world_size()
    chunks = list(t.chunk(p))
    right, left = (rank + 1) % p, (rank - 1) % p
    recv = torch.empty_like(chunks[0])
    sent = 0
    for phase in ("reduce-scatter", "all-gather"):
        for s in range(p - 1):
            if phase == "reduce-scatter":
                send_idx, recv_idx = (rank - s) % p, (rank - s - 1) % p
            else:
                send_idx, recv_idx = (rank + 1 - s) % p, (rank - s) % p
            reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, chunks[send_idx].contiguous(), right),
                                           dist.P2POp(dist.irecv, recv, left)])
            for r in reqs:
                r.wait()
            sent += chunks[send_idx].numel()
            if phase == "reduce-scatter":
                chunks[recv_idx] += recv
            else:
                chunks[recv_idx].copy_(recv)
    return t, sent


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    x = torch.randn(1000, generator=torch.Generator().manual_seed(rank))
    mine, sent = ring_all_reduce(x.clone())
    ref = x.clone(); dist.all_reduce(ref)
    err = torch.tensor([(mine - ref).abs().max().item()]); dist.all_reduce(err, op=dist.ReduceOp.MAX)
    if rank == 0:
        p, n = world_size, 1000
        print(f"p={p}: max error {err.item():.1e}; rank 0 sent {sent} elements; 2(p-1)n/p = {2 * (p - 1) * n // p}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4, free_port()), nprocs=4, join=True)
```

Output: `p=4: max error 4.8e-07; rank 0 sent 1500 elements; 2(p-1)n/p = 1500` (the small error comes from a different summation order). Each of the $2(p-1)=6$ steps sends one chunk of $n/p=250$ elements.

</details>

**Exercise 24.7 ★★ (FSDP memory).** A 13B-parameter model is trained with mixed-precision Adam (16 bytes per parameter of model state) on 16 GPUs with 80 GB each. Compare per-GPU model-state memory for DDP, ZeRO-2 and FSDP (ZeRO-3), and the memory left for activations.

<details markdown="1"><summary>Solution</summary>

```python
N, p, gpu = 13e9, 16, 80e9
cases = {"DDP": 16 * N, "ZeRO-2": 2 * N + 14 * N / p, "FSDP/ZeRO-3": 16 * N / p}
for k, b in cases.items():
    print(f"{k:12s} {b / 1e9:7.1f} GB of model state, {(gpu - b) / 1e9:7.1f} GB left")
```

Output: `DDP 208.0 GB ... -128.0 GB left` (impossible), `ZeRO-2 37.4 GB ... 42.6 GB left`, `FSDP/ZeRO-3 13.0 GB ... 67.0 GB left`. In practice FSDP also needs room for the all-gathered parameters of the unit being computed (and of the prefetched next unit), plus communication buffers.

</details>

**Exercise 24.8 ★★ (why broadcast the initial parameters).** Repeat the hand-written data parallelism of section 24.4.1 *without* the initial broadcast, and measure how different the two replicas' weights are after 50 steps.

<details markdown="1"><summary>Solution</summary>

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(1234 + rank)                     # different init, and no broadcast
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(rank)
    X, Y = torch.randn(32, 5, generator=g), torch.randn(32, 1, generator=g)
    for _ in range(50):
        opt.zero_grad()
        nn.functional.mse_loss(model(X), Y).backward()
        for p in model.parameters():
            dist.all_reduce(p.grad); p.grad /= world_size
        opt.step()
    w = model[0].weight.detach().clone()
    other = w.clone(); dist.broadcast(other, src=1)
    if rank == 0:
        print(f"max |replica 0 - replica 1| in the first-layer weights: {(w - other).abs().max():.3f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

Output: `max |replica 0 - replica 1| in the first-layer weights: 0.683` — a difference of order 1, not rounding noise: both replicas apply the *same* averaged update, so they keep their initial difference — and the averaged gradient, computed at two different points of parameter space, is not the gradient of anything sensible. DDP's broadcast at construction prevents this.

</details>

**Exercise 24.9 ★★ (unequal shards).** Rank 0 has 30 samples and rank 1 has 10. Show that averaging the two *local mean* gradients differs from the full-batch mean gradient, and fix it by all-reducing sums and the sample count. (Single-process simulation suffices.)

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
w = torch.zeros(3, requires_grad=True)
X0, X1 = torch.randn(30, 3), torch.randn(10, 3) + 2.0
y0, y1 = torch.randn(30), torch.randn(10)
def grad(X, y, reduction):
    w.grad = None
    loss = ((X @ w - y) ** 2)
    (loss.mean() if reduction == "mean" else loss.sum()).backward()
    return w.grad.clone()
full = grad(torch.cat([X0, X1]), torch.cat([y0, y1]), "mean")
avg_of_means = (grad(X0, y0, "mean") + grad(X1, y1, "mean")) / 2
sum_then_divide = (grad(X0, y0, "sum") + grad(X1, y1, "sum")) / (30 + 10)
print("full-batch mean     :", full)
print("average of means    :", avg_of_means)
print("all-reduced sums / N:", sum_then_divide)
```

Output: the full-batch gradient is `[0.2205, 0.2247, -0.8704]`; the average of means gives `[0.1071, 0.0337, -1.3184]` — wrong, (it gives the 10 samples of rank 1 three times the weight of rank 0's samples), while "sum the per-rank sums, divide by the global count" reproduces `[0.2205, 0.2247, -0.8704]` exactly. With equal shards, as `DistributedSampler` guarantees, the two coincide.

</details>

**Exercise 24.10 ★★★ (row-parallel linear as a module).** Write `RowParallelLinear(in_features, out_features)` whose forward takes an input sharded along its last dimension (each rank holds `in_features / p` columns of $X$), multiplies by its row shard of $W^\top$, and all-reduces the output, with a correct backward. Verify output and weight gradients against `nn.Linear` on 2 ranks.

<details markdown="1"><summary>Solution</summary>

The forward computes $Y=\sum_rX_rW_r^\top+b$, so it needs an all-reduce whose backward is the identity (each rank's partial output receives the full output gradient). The bias is added once, after the reduction.

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clone(); dist.all_reduce(x); return x
    @staticmethod
    def backward(ctx, g):
        return g


class RowParallelLinear(nn.Module):
    def __init__(self, full: nn.Linear):
        super().__init__()
        r, p = dist.get_rank(), dist.get_world_size()
        k = full.in_features // p
        self.cols = slice(r * k, (r + 1) * k)
        self.weight = nn.Parameter(full.weight.detach()[:, self.cols].clone())
        self.bias = nn.Parameter(full.bias.detach().clone())
    def forward(self, x_shard):
        return _AllReduce.apply(x_shard @ self.weight.T) + self.bias


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(0)
    full = nn.Linear(6, 4)
    X = torch.randn(5, 6)
    full(X).pow(2).sum().backward()
    rp = RowParallelLinear(full)
    Y = rp(X[:, rp.cols])
    Y.pow(2).sum().backward()
    ok = (torch.allclose(Y, full(X), atol=1e-6),
          torch.allclose(rp.weight.grad, full.weight.grad[:, rp.cols], atol=1e-5),
          torch.allclose(rp.bias.grad, full.bias.grad, atol=1e-5))
    res = [None] * world_size
    dist.all_gather_object(res, ok)
    if rank == 0:
        print("(output, weight grad, bias grad) per rank:", res)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

Output: `(output, weight grad, bias grad) per rank: [(True, True, True), (True, True, True)]`. Note that the bias gradient is the full one on every rank: the bias is replicated, so in a real system its gradient must be kept consistent (it is, here, because every rank receives the same output gradient).

</details>

**Exercise 24.11 ★★★ (GPipe versus 1F1B schedules).** Simulate the schedules for $p=4$ stages and $m=8$ micro-batches, with forward and backward each taking one time unit per stage. Print the timeline of stage 0 and the maximum number of micro-batches whose activations a stage holds at once.

<details markdown="1"><summary>Solution</summary>

In GPipe a stage holds all $m$ micro-batches before its first backward. In 1F1B, stage $s$ does $p-s$ warm-up forwards and then alternates one forward and one backward, so it never holds more than $p-s$.

```python
def stage_ops(schedule, s, p, m):
    if schedule == "gpipe":
        return [("F", j) for j in range(m)] + [("B", j) for j in range(m)]
    warm = min(p - s, m)
    ops = [("F", j) for j in range(warm)]
    f, b = warm, 0
    while b < m:
        ops.append(("B", b)); b += 1
        if f < m:
            ops.append(("F", f)); f += 1
    return ops

def peak_in_flight(ops):
    live = peak = 0
    for kind, _ in ops:
        live += 1 if kind == "F" else -1
        peak = max(peak, live)
    return peak

p, m = 4, 8
for sched in ("gpipe", "1f1b"):
    ops0 = stage_ops(sched, 0, p, m)
    print(f"{sched:5s} stage 0 order: {' '.join(k + str(j) for k, j in ops0)}")
    print(f"      peak micro-batches held per stage: {[peak_in_flight(stage_ops(sched, s, p, m)) for s in range(p)]}")
```

Output: GPipe's stage 0 runs `F0 ... F7 B0 ... B7` and every stage holds up to 8 micro-batches; 1F1B's stage 0 runs `F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7` and holds at most `[4, 3, 2, 1]` micro-batches at stages 0–3. Same bubble, much less activation memory. (This simulation tracks order and memory only; a full time-step simulation with dependencies between stages also reproduces the $(p-1)/(m+p-1)$ bubble.)

</details>

**Exercise 24.12 ★★★ (overlapping gradient communication by hand).** Implement DDP's key trick without DDP: register `register_post_accumulate_grad_hook` on every parameter to launch an *asynchronous* all-reduce as soon as its gradient is ready, wait for all handles before the optimizer step, and check that the result equals the synchronous version.

<details markdown="1"><summary>Solution</summary>

```python
import os
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    results = []
    for overlap in (False, True):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        handles, order = [], []
        if overlap:
            def hook(p):
                order.append(tuple(p.shape))
                handles.append((p, dist.all_reduce(p.grad, async_op=True)))   # launched during backward
            for p in model.parameters():
                p.register_post_accumulate_grad_hook(hook)
        g = torch.Generator().manual_seed(rank)
        for step in range(5):
            x, y = torch.randn(16, 10, generator=g), torch.randn(16, 1, generator=g)
            opt.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            if overlap:
                for p, h in handles:
                    h.wait(); p.grad /= world_size
                handles.clear()
            else:
                for p in model.parameters():
                    dist.all_reduce(p.grad); p.grad /= world_size
            opt.step()
        results.append([p.detach().clone() for p in model.parameters()])
    diff = max((a - b).abs().max().item() for a, b in zip(*results))
    if rank == 0:
        print("order in which gradients became ready (first step):", order[:6])
        print(f"max |overlapped - synchronous| = {diff:.1e}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2, free_port()), nprocs=2, join=True)
```

Output: the hooks fire from the *last* layer to the first (`(1,)`, `(1, 32)`, `(32,)`, `(32, 32)`, `(32,)`, `(32, 10)`), and the overlapped result equals the synchronous one (`0.0e+00`). While the all-reduce of the last layer's gradient runs, autograd is already computing the earlier layers' gradients. DDP adds bucketing on top, so that dozens of small tensors share one message.

</details>

## 24.13 Projects

!!! example "Project 24.1 — A scaling study"
    Train one model (a ResNet from [Chapter 13](13-cnns.md) or the GPT of [Chapter 16](16-language-models.md)) with DDP on 1, 2, 4, 8 GPUs (or CPU processes). Measure throughput (samples/s), scaling efficiency, time spent in communication (profiler), and the effect of `bucket_cap_mb`, `gradient_as_bucket_view`, a bf16 communication hook and gradient accumulation. Fit the $\alpha$–$\beta$ model to your measurements and predict the efficiency at 64 devices.

!!! example "Project 24.2 — Distributed training of an interatomic potential (science)"
    Train an energy-and-force model ([Chapter 28](28-ml-interatomic-potentials.md)) on a dataset of a few hundred thousand atomic configurations with DDP. Variable-size graphs make per-rank workloads unequal: implement a sampler that balances the total number of atoms (not structures) per rank per step, and compare step-time variance and throughput with `DistributedSampler`. Use the `join` context manager or a custom solution to handle uneven final batches without hangs.

!!! example "Project 24.3 — From scratch to FSDP2"
    Extend Worked example 24.1 to ZeRO-3: keep only parameter shards between steps, all-gather each layer's parameters just before it runs (with forward pre-hooks), free them afterwards, re-gather in backward (with full backward pre-hooks), and reduce-scatter gradients. Validate against single-process training and against `fully_shard`, then measure peak memory per rank as a function of the number of ranks.

!!! example "Project 24.4 — 2D parallelism on a mesh"
    On 4 processes, build a `(dp=2, tp=2)` `DeviceMesh`. Apply tensor parallelism (`ColwiseParallel`/`RowwiseParallel`) to the MLPs of a small transformer over the `tp` dimension and `fully_shard` over the `dp` dimension. Check correctness against a single process, then inspect which collectives run on which sub-mesh with the profiler.

## 24.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Communication-efficient training across slow links (multiple data centres, commodity networks) | Local SGD / DiLoCo-style infrequent synchronization, gradient compression (PowerSGD, 1-bit Adam), asynchronous methods with staleness control | ICML, NeurIPS, MLSys |
| Automatic parallelization: choosing the best combination of data, tensor, pipeline, sequence and expert parallelism for a model and cluster | Cost models plus search or integer programming (Alpa, nnScaler-type planners), compiler-integrated sharding propagation with DTensor | OSDI, SOSP, MLSys, ASPLOS |
| Fault tolerance at the scale of tens of thousands of accelerators | Fast in-memory checkpointing, elastic training, hot spares, straggler detection and mitigation | NSDI, SC, EuroSys |
| Pipeline schedules with no bubble and bounded memory | Zero-bubble schedules (splitting backward into input- and weight-gradient passes), interleaving, and their automatic generation | ICLR, MLSys, PPoPP |
| Scaling scientific models (graph networks for materials and molecules, PDE surrogates on huge meshes) where data are irregular | Graph and domain partitioning with halo exchange, load balancing by atom/edge counts, spatial (domain-decomposition) parallelism | SC, Journal of Chemical Theory and Computation, npj Computational Materials |

## 24.15 Summary

- Choose the parallelism by the bottleneck: data parallel for throughput; ZeRO/FSDP when model state does not fit; tensor parallel inside fast nodes for huge layers; pipeline parallel across nodes for depth; sequence/context parallel for long inputs.
- `torch.distributed`: one process per device, `init_process_group` with `nccl` (GPU) or `gloo` (CPU), ranks and process groups; every rank must call every collective in the same order.
- Collectives: broadcast, all-reduce, all-gather, reduce-scatter, all-to-all, point-to-point; async variants return `Work` handles. All-reduce = reduce-scatter + all-gather.
- Ring all-reduce costs $2(p-1)\alpha+2\frac{p-1}{p}n\beta$: bandwidth-optimal and nearly independent of $p$; buckets amortize latency.
- DDP = broadcast at start + bucketed, overlapped gradient all-reduce. Use `DistributedSampler` with `set_epoch`, `no_sync` for accumulation, rank-0 checkpoints and `model.module`.
- ZeRO stages shard optimizer state, gradients and parameters; FSDP2 (`fully_shard`) shards parameters as `DTensor`s per unit, all-gathering just in time.
- Tensor parallelism: column-parallel then row-parallel layers need one all-reduce per MLP; `DeviceMesh` + `parallelize_module` automate it. Pipeline parallelism: micro-batches, bubble $(p-1)/(m+p-1)$, 1F1B to save memory.
- Launch with `torchrun` (single node, multi-node, SLURM); checkpoint sharded state with `torch.distributed.checkpoint`; debug hangs with timeouts, `TORCH_DISTRIBUTED_DEBUG`, `monitored_barrier` and stack dumps.

**Quiz:** [100 questions on this chapter](../quizzes/24-distributed-training-quiz.md)

**Further reading:**

- PyTorch documentation: "Distributed communication package — torch.distributed", "DistributedDataParallel", "FullyShardedDataParallel" and `torch.distributed.fsdp.fully_shard`, "torchrun (Elastic Launch)", "Tensor Parallelism — torch.distributed.tensor.parallel", "Pipeline Parallelism — torch.distributed.pipelining", "Distributed Checkpoint — torch.distributed.checkpoint" (all at [pytorch.org/docs/stable](https://pytorch.org/docs/stable/index.html)).
- S. Li et al., "PyTorch Distributed: Experiences on accelerating data parallel training" (VLDB 2020).
- Y. Zhao et al., "PyTorch FSDP: Experiences on scaling fully sharded data parallel" (VLDB 2023).
- S. Rajbhandari et al., "ZeRO: Memory optimizations toward training trillion parameter models" (SC 2020).
- M. Shoeybi et al., "Megatron-LM: Training multi-billion parameter language models using model parallelism" (2019); D. Narayanan et al., "Efficient large-scale language model training on GPU clusters using Megatron-LM" (SC 2021).
- Y. Huang et al., "GPipe: Efficient training of giant neural networks using pipeline parallelism" (NeurIPS 2019); P. Qi et al., "Zero bubble pipeline parallelism" (ICLR 2024).
- V. Korthikanti et al., "Reducing activation recomputation in large transformer models" (2022).
- P. Patarasuk and X. Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations" (JPDC 2009); P. Goyal et al., "Accurate, large minibatch SGD: Training ImageNet in 1 hour" (2017).
