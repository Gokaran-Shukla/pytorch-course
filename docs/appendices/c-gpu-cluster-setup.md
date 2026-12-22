# Appendix C — GPUs, CUDA versions, SLURM clusters, environments and containers

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This appendix is a practical field guide for running the course's code (and your research) on GPUs: on a workstation, in the cloud, or on a shared cluster managed by SLURM. It explains the layers of the GPU software stack and how their versions must fit together, how to choose and install the right PyTorch build, how to manage environments with venv, conda or uv, how to use containers (Docker and Apptainer), how to write SLURM job scripts for single-GPU, multi-GPU and multi-node `torchrun` jobs, which environment variables matter, how to check that a GPU actually works, and how to diagnose the failures that every cluster user meets sooner or later. Examples use generic names (a partition called `gpu`, a project directory `/project/myproj`); adapt them to your site's documentation.

Related chapters: installation basics in [Chapter 1](../chapters/01-getting-started.md), performance and CUDA semantics in [Chapter 23](../chapters/23-performance.md), distributed training in [Chapter 24](../chapters/24-distributed-training.md), compiling extensions in [Chapter 25](../chapters/25-custom-ops-extensions.md).

---

## C.1 The GPU software stack, layer by layer

A PyTorch program on an NVIDIA GPU depends on five layers. Most installation problems come from a mismatch between two of them.

| Layer | What it is | Where it comes from | How to see its version |
|---|---|---|---|
| GPU hardware | the device, identified by its **compute capability** (e.g. 8.0) | the machine | `nvidia-smi --query-gpu=name,compute_cap --format=csv` |
| Kernel driver | the `nvidia` kernel module + user-space driver library (`libcuda.so`) | installed by the system administrator | `nvidia-smi` (top line: "Driver Version") |
| CUDA runtime and libraries | `libcudart`, cuBLAS, cuDNN, cuFFT, NCCL, ... | **bundled with the PyTorch wheel** (as `nvidia-*` pip packages) or with the container | `torch.version.cuda`, `torch.backends.cudnn.version()`, `torch.cuda.nccl.version()` |
| CUDA toolkit (compiler) | `nvcc`, headers; needed only to *compile* CUDA code | a module (`module load cuda/...`), a conda package or a container | `nvcc --version` |
| PyTorch | the framework, compiled for specific CUDA versions and GPU architectures | pip, conda-forge, or a container | `torch.__version__`, `torch.cuda.get_arch_list()` |

Three facts resolve most confusion:

1. **The driver is the only layer you usually cannot change** on a shared machine. A driver supports every CUDA runtime up to the version printed as "CUDA Version" in the `nvidia-smi` header (this is the *maximum supported*, not an installed toolkit). Newer drivers run older runtimes; an older driver cannot run a newer runtime (beyond the limited "minor version compatibility" within one CUDA major release, which has caveats for JIT-compiled code).
2. **PyTorch pip wheels bring their own CUDA runtime, cuBLAS, cuDNN and NCCL.** You do *not* need a system CUDA toolkit to *run* PyTorch on a GPU, only a sufficiently new driver. A `module load cuda` is needed only when you compile CUDA code yourself (custom extensions, some third-party packages), and then its version should match `torch.version.cuda` as closely as possible.
3. **Compute capability decides which compiled kernels can run.** PyTorch wheels are compiled for a list of architectures (`torch.cuda.get_arch_list()`, for example `['sm_80', 'sm_86', 'sm_90', ...]`) plus PTX for forward compatibility. A brand-new GPU generation may need a newer PyTorch (and CUDA) release; a very old GPU may be dropped from new wheels.

Common compute capabilities:

| Compute capability | Architecture (examples) | Notes for PyTorch users |
|---|---|---|
| 7.0 | Volta (V100) | no bf16 tensor cores; fp16 mixed precision with GradScaler |
| 7.5 | Turing (T4, RTX 20xx) | fp16 tensor cores; common in inference clouds |
| 8.0 | Ampere data centre (A100) | bf16 and TF32 tensor cores; large HBM |
| 8.6 / 8.7 | Ampere consumer and embedded (RTX 30xx, A10, Jetson Orin) | bf16 support; less memory |
| 8.9 | Ada (L4, L40S, RTX 40xx) | fp8 tensor cores (with suitable software) |
| 9.0 | Hopper (H100, H200) | fp8, larger shared memory, NVLink 4 |
| 10.x / 12.x | Blackwell (data centre / consumer) | needs recent CUDA 12.8+ era wheels |

AMD GPUs use ROCm instead of CUDA; PyTorch provides ROCm wheels, and the Python API is the same (`torch.cuda.*` works with HIP underneath; `torch.version.hip` is set). Apple GPUs use the `mps` device ([Chapter 1](../chapters/01-getting-started.md)).

The following script reports the whole stack as PyTorch sees it. It runs everywhere: on a machine without a GPU it says so instead of failing.

```python
import os
import platform
import sys
import torch

def env_report():
    print(f"python        : {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    print(f"torch         : {torch.__version__}")
    print(f"built for CUDA: {torch.version.cuda}  (None = CPU or ROCm build)")
    print(f"ROCm/HIP      : {getattr(torch.version, 'hip', None)}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CPU threads   : {torch.get_num_threads()}  (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')})")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"CUDA_VISIBLE_DEVICES = {visible!r}")
    if torch.cuda.is_available():
        print(f"cuDNN         : {torch.backends.cudnn.version()}")
        print(f"arch list     : {torch.cuda.get_arch_list()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  cuda:{i} {p.name}  cc {p.major}.{p.minor}  {p.total_memory / 2**30:.1f} GiB  "
                  f"{p.multi_processor_count} SMs")
        print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    else:
        print("No usable CUDA GPU: running on CPU.")

env_report()
```

**What you should see.** On a GPU node, the lines list each visible device with its name, compute capability, memory and number of streaming multiprocessors. On a CPU-only machine (like the one used to test this course) `CUDA available: False` and the final line `No usable CUDA GPU: running on CPU.` For a complete diagnostic to attach to a bug report, run `python -m torch.utils.collect_env`, which also lists driver, compilers and relevant packages.

---

## C.2 Picking the right PyTorch build

### Decide what you need

1. **Which accelerator?** NVIDIA (CUDA), AMD (ROCm), Apple (MPS, included in the default macOS wheels) or none (CPU).
2. **Which CUDA variant?** The driver on your machines must support it. Check the "CUDA Version" in `nvidia-smi` on the *compute* nodes (login nodes may have no GPU or a different driver). Choose the newest CUDA variant offered for your PyTorch version that this driver supports.
3. **Which PyTorch version?** For a new project, the latest stable release. For reproducing a paper, the version it used. Pin it.

### Install commands

PyTorch publishes wheels for each CUDA variant on its own package index. The selector on pytorch.org ("Get Started") prints the exact command; the pattern is:

```bash
# CUDA 12.6 build (example variant; the available variants change with each release)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# CPU-only build (much smaller download; ideal for login nodes, CI, laptops)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# ROCm build for AMD GPUs (example variant)
pip install torch --index-url https://download.pytorch.org/whl/rocm6.3

# Pin an exact version for reproducibility
pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
```

A plain `pip install torch` from PyPI gives the default variant for your platform (on Linux, a recent CUDA build). Install torchvision/torchaudio *from the same index in the same command* so that their versions match torch.

!!! warning "conda channels"
    PyTorch no longer publishes official packages to its own Anaconda channel (`-c pytorch`); recent versions are installed with pip (inside a conda environment if you like conda for everything else) or from community-maintained conda-forge builds. Mixing a conda-installed `pytorch` with a pip-installed `torch` in one environment produces two copies and confusing import errors; use one source per environment.

### Verify the install

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

On a GPU node you want something like `2.x.y+cu126 12.6 True`. If you see `+cpu`, `None`, `False`, you installed the CPU build. If the version shows CUDA but `is_available()` is `False`, see Section C.11.

---

## C.3 Environments: venv, conda and uv

Always install into an isolated environment, never into the system Python or your user site-packages (`pip install --user` leaks packages into every environment and causes "works in one job, fails in another" mysteries).

### venv + pip (standard library)

```bash
module load python/3.12            # cluster: choose a Python first (name varies by site)
python -m venv /project/myproj/envs/torch27
source /project/myproj/envs/torch27/bin/activate
python -m pip install --upgrade pip
pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
pip install numpy scipy matplotlib
pip freeze > requirements-lock.txt  # record exact versions
```

### conda / mamba

Useful when you need non-Python dependencies (compilers, MPI, HDF5) from one package manager:

```bash
conda create -p /project/myproj/envs/torch27 python=3.12 -y
conda activate /project/myproj/envs/torch27
pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
conda env export --no-builds > environment.yml
```

Use `-p /path` (prefix) environments on clusters so that they live on a project filesystem with enough quota.

### uv

`uv` is a fast, Rust-based replacement for pip/venv with lock files:

```bash
uv venv /project/myproj/envs/torch27 --python 3.12
source /project/myproj/envs/torch27/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
# or, in a uv-managed project, declare the PyTorch index in pyproject.toml and run:
uv lock && uv sync
```

`uv pip install torch --torch-backend=auto` can pick the CUDA variant matching the detected driver; run it on a GPU node, not on a login node without GPUs.

### Cluster-specific advice

- **Where to put environments**: home directories often have small quotas and limits on the *number of files* (inodes); an environment with PyTorch has tens of thousands of files. Put environments on a project filesystem, or inside a container image (a single file, Section C.4).
- **Caches**: pip, uv and conda download caches can fill your home quota. Point them elsewhere: `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `CONDA_PKGS_DIRS`.
- **Login versus compute nodes**: install on a node with the same CPU architecture and operating system as the compute nodes (and internet access, if compute nodes have none).
- **Modules**: `module purge` at the top of job scripts, then load exactly what you need, so jobs do not inherit whatever your interactive shell had loaded.
- **Record everything**: save `pip freeze`/`uv.lock`/`environment.yml` with your results.

---

## C.4 Containers: Docker and Apptainer

A container packages the operating-system libraries, Python, PyTorch and your dependencies into one image. The GPU *driver* stays on the host and is injected into the container at run time, so the image's CUDA runtime must be supported by the host driver (the same rule as C.1).

### Docker (workstations and cloud)

Docker needs the NVIDIA Container Toolkit on the host to pass GPUs through.

```bash
# Run an official PyTorch image interactively with all GPUs and the current directory mounted
docker run --rm -it --gpus all --ipc=host -v "$PWD":/workspace -w /workspace \
    pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime \
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

`--ipc=host` (or a large `--shm-size`) matters: DataLoader workers share batches through `/dev/shm`, whose default size in Docker (64 MB) causes "bus error" crashes. A minimal Dockerfile for a project:

```bash
# Dockerfile
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
RUN pip install --no-cache-dir numpy scipy matplotlib
WORKDIR /workspace
COPY . /workspace
CMD ["python", "train.py"]
```

Use `-devel` image variants (which include `nvcc`) only when you compile CUDA extensions; `-runtime` images are much smaller.

### Apptainer (formerly Singularity) on HPC clusters

Most clusters do not allow Docker (it needs root privileges). **Apptainer** runs containers as your own user, reads Docker images, and stores an image as a single `.sif` file, which is also kind to filesystems with inode limits.

```bash
# Convert a Docker image into a SIF file (once, on a node with internet access)
apptainer pull pytorch_2.7.1.sif docker://pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

# Run a script inside it; --nv injects the host's NVIDIA driver libraries and GPU devices
apptainer exec --nv --bind /project/myproj:/project/myproj pytorch_2.7.1.sif \
    python -c "import torch; print(torch.cuda.is_available())"
```

To add your own packages, build from a definition file:

```bash
# torch_env.def
Bootstrap: docker
From: pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

%post
    pip install --no-cache-dir numpy scipy matplotlib

%environment
    export OMP_NUM_THREADS=1

# build (some sites allow --fakeroot builds; otherwise build elsewhere and copy the .sif)
apptainer build torch_env.sif torch_env.def
```

Notes: your home directory, the current directory and `/tmp` are usually bound automatically; other filesystems need `--bind`. Inside the container you are the same user as outside. `--nv` is the GPU switch; forgetting it gives `torch.cuda.is_available() == False`. For AMD GPUs the switch is `--rocm`. Set `APPTAINER_CACHEDIR` to a large filesystem before `pull`, since layer caches are big.

---

## C.5 SLURM essentials

SLURM is the most common batch scheduler on clusters. You describe the resources a job needs; SLURM queues it and runs it on suitable nodes.

| Command | Purpose |
|---|---|
| `sinfo` | list partitions (queues) and node states |
| `sbatch job.sh` | submit a batch script; prints the job id |
| `squeue -u $USER` | your queued and running jobs |
| `scancel <jobid>` | cancel a job |
| `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode` | accounting for finished jobs |
| `scontrol show job <jobid>` | full details of a job (including why it is pending) |
| `srun --pty ...` | run an interactive command or shell on allocated resources |
| `salloc ...` | allocate resources and get a shell from which you can `srun` |

Key resource options (as `#SBATCH` lines in a script or flags to `srun`/`salloc`):

| Option | Meaning |
|---|---|
| `--partition=gpu` | which queue; GPU nodes are often in their own partition |
| `--nodes=N` | number of nodes |
| `--ntasks-per-node=T` | processes (tasks) per node; for `torchrun` launchers usually 1 |
| `--gpus-per-node=G` (or `--gres=gpu:G`) | GPUs per node; some sites also accept a type, `--gres=gpu:a100:2` |
| `--cpus-per-task=C` | CPU cores per task (data loading needs cores!) |
| `--mem=64G` / `--mem-per-gpu=` | host RAM |
| `--time=24:00:00` | wall-clock limit; the job is killed when it expires |
| `--output=logs/%x-%j.out` | log file (`%x` job name, `%j` job id) |
| `--signal=B:USR1@300` | send `SIGUSR1` to the batch script 300 s before the time limit (for checkpointing) |
| `--array=0-9` | job array: ten jobs with `SLURM_ARRAY_TASK_ID` = 0..9 |

Interactive sessions are the best way to debug the environment before submitting long jobs:

```bash
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty bash
nvidia-smi
source /project/myproj/envs/torch27/bin/activate
python -c "import torch; print(torch.cuda.is_available())"
```

SLURM exports variables into every task: `SLURM_JOB_ID`, `SLURM_JOB_NUM_NODES`, `SLURM_JOB_NODELIST`, `SLURM_NODEID`, `SLURM_PROCID` (global task rank), `SLURM_LOCALID` (rank within the node), `SLURM_NTASKS`, `SLURM_CPUS_PER_TASK`, `SLURM_ARRAY_TASK_ID`. GPUs allocated to the job are exposed through `CUDA_VISIBLE_DEVICES`, renumbered from 0 inside the job.

---

## C.6 A single-GPU job script

```bash
#!/bin/bash
#SBATCH --job-name=train-single
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@300

set -euo pipefail
module purge
module load python/3.12                     # site-specific; or use a container instead
source /project/myproj/envs/torch27/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1                   # logs appear immediately, not at exit
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job ${SLURM_JOB_ID} on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Forward the pre-timeout signal to Python so it can checkpoint
trap 'echo "caught USR1, forwarding"; kill -USR1 "$PID"; wait "$PID"' USR1
python train.py --config configs/base.yaml --checkpoint-dir /project/myproj/ckpt/${SLURM_JOB_ID} &
PID=$!
wait "$PID"
```

The trap pattern matters because `bash` does not pass signals to a foreground child; running Python in the background and `wait`ing lets the script forward `SIGUSR1`. In Python, handle it by saving a checkpoint ([Chapter 10](../chapters/10-training-loop.md)):

```python
import os
import signal
import torch

STOP = {"requested": False}

def _on_usr1(signum, frame):
    STOP["requested"] = True             # do NOT save inside the handler; set a flag

signal.signal(signal.SIGUSR1, _on_usr1)

def training_loop(model, opt, steps, ckpt_path):
    for step in range(steps):
        loss = model(torch.randn(8, 4)).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if STOP["requested"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt_path)
            return f"checkpointed at step {step}, exiting cleanly"
    return "finished"

torch.manual_seed(0)
model = torch.nn.Linear(4, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
os.kill(os.getpid(), signal.SIGUSR1)     # simulate SLURM's warning signal for this demo
import tempfile
print(training_loop(model, opt, 100, os.path.join(tempfile.mkdtemp(), "ckpt.pt")))
```

**What you should see.**

```text
checkpointed at step 0, exiting cleanly
```

The handler only sets a flag; the loop checks it at a safe point (after an optimizer step) and saves a consistent checkpoint. Combined with `sbatch --requeue` or a follow-up job that resumes from the latest checkpoint, this makes long trainings robust to time limits and preemption.

---

## C.7 Multi-GPU on one node with `torchrun`

`torchrun` ([Chapter 24](../chapters/24-distributed-training.md)) starts one process per GPU and sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` for each. On a single node, `--standalone` sets up the rendezvous automatically:

```bash
#!/bin/bash
#SBATCH --job-name=ddp-1node
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            # ONE launcher task; torchrun spawns the workers
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32             # cores shared by the 4 workers (8 each)
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module purge
source /project/myproj/envs/torch27/bin/activate
export OMP_NUM_THREADS=8               # cores per worker = cpus-per-task / GPUs

torchrun --standalone --nproc_per_node=4 train_ddp.py --config configs/base.yaml
```

Inside `train_ddp.py`, each process selects its GPU with `LOCAL_RANK`:

```python
# gpu-only
import os
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")                 # reads RANK, WORLD_SIZE, MASTER_* from env
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)                       # BEFORE creating tensors/models on the GPU
device = torch.device("cuda", local_rank)

model = torch.nn.Linear(1024, 1024).to(device)
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
x = torch.randn(64, 1024, device=device)
ddp(x).sum().backward()
if dist.get_rank() == 0:
    print("world size", dist.get_world_size(), "| grads synchronised")
dist.destroy_process_group()
```

---

## C.8 Multi-node jobs

For several nodes, start **one `torchrun` per node** with `srun`, and let them meet at a rendezvous endpoint on the first node:

```bash
#!/bin/bash
#SBATCH --job-name=ddp-multinode
#SBATCH --partition=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1            # one torchrun launcher per node
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module purge
source /project/myproj/envs/torch27/bin/activate
export OMP_NUM_THREADS=8

# First node of the allocation hosts the rendezvous
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))   # job-specific port avoids collisions

# Useful while bringing a new setup up; remove once it works
export NCCL_DEBUG=WARN
# export NCCL_SOCKET_IFNAME=ib0        # pick the right network interface if NCCL chooses a wrong one

srun --kill-on-bad-exit=1 torchrun \
    --nnodes="$SLURM_JOB_NUM_NODES" \
    --nproc_per_node=4 \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    train_ddp.py --config configs/base.yaml
```

`srun` starts the command once per task (here once per node); each `torchrun` spawns 4 workers and they all rendezvous through the `c10d` store at `MASTER_ADDR:MASTER_PORT`, giving a world of 16 processes. `--kill-on-bad-exit=1` stops the whole job if any task dies, instead of leaving the others hanging until the time limit.

**Alternative without `torchrun`.** Some sites prefer `srun` to start *every* worker directly (`--ntasks-per-node=4`, one task per GPU). Then your script derives ranks from SLURM variables. A helper that works in both worlds (and in a plain single process):

```python
import os

def dist_env():
    """Return (rank, local_rank, world_size) from torchrun or SLURM variables, defaulting to 1 process."""
    if "RANK" in os.environ:                                   # launched by torchrun
        return int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if "SLURM_PROCID" in os.environ and int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        return (int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_LOCALID"]),
                int(os.environ["SLURM_NTASKS"]))
    return 0, 0, 1                                             # plain `python script.py`

print("rank, local_rank, world_size =", dist_env())
```

**What you should see** when run outside any launcher: `rank, local_rank, world_size = (0, 0, 1)`. With srun-launched tasks you must also export `MASTER_ADDR`/`MASTER_PORT` (as in the script above) and call `init_process_group(backend="nccl", rank=rank, world_size=world_size)`.

**Testing distributed code without GPUs.** The `gloo` backend runs on CPUs, so you can test collectives and DDP logic on a laptop or login node before burning GPU hours:

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    t = torch.tensor([float(rank + 1)])
    dist.all_reduce(t)                                   # sum over ranks: 1 + 2 = 3
    if rank == 0:
        print(f"all_reduce over {world_size} processes ->", t.item())
    dist.destroy_process_group()

if __name__ == "__main__":
    import socket
    with socket.socket() as s:                           # find a free port
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    mp.spawn(worker, args=(2, port), nprocs=2, join=True)
```

**What you should see.**

```text
all_reduce over 2 processes -> 3.0
```

---

## C.9 Environment variables that matter

| Variable | Effect | Typical value / advice |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | which GPUs a process sees (renumbered from 0) | set by SLURM; set manually only on unmanaged machines |
| `OMP_NUM_THREADS` | CPU threads for PyTorch intra-op parallelism and OpenMP libraries | cores per process; `torchrun` defaults it to 1 if unset |
| `PYTORCH_CUDA_ALLOC_CONF` | caching-allocator options | `expandable_segments:True` reduces fragmentation OOMs |
| `CUDA_LAUNCH_BLOCKING` | make kernel launches synchronous | `1` only while debugging (slow) |
| `TORCH_HOME` | cache for hub models and weights | a project filesystem, not `$HOME` |
| `HF_HOME` | Hugging Face cache (datasets, models) | a project/scratch filesystem |
| `TMPDIR` | temporary files (compiler caches, extraction) | node-local scratch if available |
| `TORCHINDUCTOR_CACHE_DIR` | where `torch.compile` caches compiled kernels | a persistent, shared location to reuse compilations across jobs |
| `TORCH_EXTENSIONS_DIR` | build directory for `cpp_extension.load*` | a writable location with space |
| `TORCH_CUDA_ARCH_LIST` | GPU architectures for compiling extensions | e.g. `"8.0;9.0"`, matching your GPUs |
| `MASTER_ADDR`, `MASTER_PORT` | rendezvous address for `init_process_group` | set in multi-node scripts |
| `RANK`, `LOCAL_RANK`, `WORLD_SIZE` | process identity (set by `torchrun`) | read, do not set by hand with torchrun |
| `NCCL_DEBUG` | NCCL logging | `WARN` normally, `INFO` when debugging hangs |
| `NCCL_SOCKET_IFNAME` | network interface for NCCL bootstrap/sockets | e.g. `ib0` or `eth0` when auto-detection picks a wrong one |
| `NCCL_IB_DISABLE` | disable InfiniBand | `1` only for debugging; it makes multi-node training much slower |
| `TORCH_NCCL_BLOCKING_WAIT` / `TORCH_NCCL_ASYNC_ERROR_HANDLING` | how NCCL errors and timeouts surface | defaults are usually fine; see the distributed docs |
| `TORCH_DISTRIBUTED_DEBUG` | extra checks for collectives | `DETAIL` while debugging mismatched collectives |
| `PYTHONUNBUFFERED` | unbuffered stdout | `1` in batch jobs so logs appear immediately |

---

## C.10 Checking that a GPU actually works

`torch.cuda.is_available()` returning `True` only means a driver and a device were found. Before a long job, check that kernels run, that the speed is plausible, and that memory is what you expect:

```python
# gpu-only
import time
import torch

assert torch.cuda.is_available(), "no GPU visible to PyTorch"
dev = torch.device("cuda")
print(torch.cuda.get_device_name(dev), torch.cuda.get_device_capability(dev))

# 1) correctness: GPU and CPU results agree
a = torch.randn(512, 512)
print("matmul agrees with CPU:", torch.allclose((a.to(dev) @ a.to(dev)).cpu(), a @ a, atol=1e-3))

# 2) speed: TFLOP/s of a large matmul (bf16 if supported)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
n = 8192
x = torch.randn(n, n, device=dev, dtype=dtype)
for _ in range(3):
    x @ x                                         # warm-up (cuBLAS heuristics, clocks)
torch.cuda.synchronize()
t0 = time.perf_counter()
reps = 20
for _ in range(reps):
    x @ x
torch.cuda.synchronize()                          # wait for the GPU before stopping the clock
dt = (time.perf_counter() - t0) / reps
print(f"{2 * n**3 / dt / 1e12:.1f} TFLOP/s in {dtype}")

# 3) memory: what the allocator sees
free, total = torch.cuda.mem_get_info()
print(f"free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB")
print(torch.cuda.memory_summary(abbreviated=True)[:400])
```

Compare the TFLOP/s with the GPU's datasheet value for that precision: a healthy data-centre GPU typically reaches 60–80% of the dense peak on this test. A result 10× too low points to a throttled or misconfigured GPU, a CPU build, or a forgotten `synchronize()`. Useful complementary commands:

```bash
nvidia-smi                                   # driver, utilisation, memory, running processes
nvidia-smi topo -m                           # GPU-GPU and GPU-NIC topology (NVLink vs PCIe)
nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,power.draw --format=csv -l 5
python -m torch.utils.collect_env            # full environment report
```

While a job runs, `srun --jobid=<id> --overlap --pty nvidia-smi` (where allowed) shows whether your GPUs are actually busy. Low utilisation usually means the input pipeline is the bottleneck ([Chapter 9](../chapters/09-data-pipelines.md)): add DataLoader workers (and the CPU cores for them) or move preprocessing offline.

---

## C.11 Common cluster failures and how to fix them

| Symptom | Likely cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` on a GPU node | CPU-only wheel (`torch.__version__` ends in `+cpu`); job did not request GPUs; running on the login node; container started without `--nv` | install a CUDA wheel; add `--gpus-per-node`/`--gres`; run inside the job; add `--nv` |
| `RuntimeError: The NVIDIA driver on your system is too old` | wheel's CUDA runtime newer than the driver supports | install a wheel for an older CUDA variant, or ask admins about the driver |
| `no kernel image is available for execution on the device` | PyTorch or an extension not compiled for this GPU's compute capability | newer PyTorch for new GPUs; for extensions, set `TORCH_CUDA_ARCH_LIST` and rebuild |
| `ImportError: libcudart.so.12: cannot open shared object file` (in some package) | a package expects a system CUDA toolkit | `module load cuda/<matching version>`, or install the package's wheel that bundles CUDA |
| `undefined symbol` when importing an extension | extension built against a different PyTorch version | rebuild inside the same environment (`pip install --no-build-isolation`) |
| `CUDA out of memory` although `nvidia-smi` shows free memory on *another* GPU | process runs on the wrong device (e.g. everything on `cuda:0`) | set the device from `LOCAL_RANK`; check `CUDA_VISIBLE_DEVICES` |
| `CUDA out of memory` with fragmented memory | allocator fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, smaller batch, activation checkpointing ([Chapter 23](../chapters/23-performance.md)) |
| DataLoader crashes with `Bus error` or "unable to write to file </torch_...>" | `/dev/shm` too small (containers) | `--ipc=host` or `--shm-size=16g` in Docker; fewer workers; ask admins for larger shm |
| Training is slow, GPU utilisation 20–40% | data loading on too few cores; slow shared filesystem | request more `--cpus-per-task`, raise `num_workers`, stage data to node-local SSD, use larger files |
| Multi-node job hangs at `init_process_group` | wrong `MASTER_ADDR`/port, firewall, mismatched `--nnodes`, one node failed to start | print variables on every rank, use a job-specific port, `--kill-on-bad-exit=1`, `NCCL_DEBUG=INFO` |
| NCCL errors mentioning sockets or interfaces | NCCL picked a wrong network interface | set `NCCL_SOCKET_IFNAME` to the cluster's high-speed interface |
| Hang in the middle of training | ranks executing different collectives (e.g. a rank skipped a step), or one rank crashed | `TORCH_DISTRIBUTED_DEBUG=DETAIL`; ensure every rank runs the same collectives; check all ranks' logs |
| Job killed with `oom-kill` / `OUT_OF_MEMORY` state in `sacct` | *host* RAM exceeded (not GPU memory), often by DataLoader workers each holding a dataset copy | raise `--mem`, reduce workers, use memory-mapped datasets |
| Job killed at the time limit, no checkpoint | no pre-timeout handling | `--signal=B:USR1@300` plus a checkpoint handler (Section C.6) and resumable training |
| Different results on every run | non-deterministic kernels, different number of workers/GPUs | seeds and determinism settings ([Chapter 10](../chapters/10-training-loop.md)); record the full configuration |
| Disk quota exceeded in `$HOME` | pip/conda/HF/torch caches, environments, checkpoints | move caches with `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`; keep environments and outputs on project storage |
| `torch.compile` recompiles in every job | compile cache in a temporary directory | set `TORCHINDUCTOR_CACHE_DIR` to persistent storage |
| Very slow first epoch on a shared filesystem, fine later | metadata-heavy reads of millions of small files | pack data into a few large files (WebDataset-style shards, HDF5, memory-mapped arrays) |
| Job pending forever with reason `QOSMaxGRESPerUser` or `Resources` | you asked for more than the policy allows, or the cluster is busy | `scontrol show job <id>` for the reason; request fewer GPUs or a shorter time |

A debugging routine that resolves most of these: (1) reproduce in an interactive session on the same partition; (2) run the environment report of Section C.1 and `nvidia-smi`; (3) run the GPU check of Section C.10; (4) for distributed jobs, run the `gloo` CPU test, then a 2-GPU single-node `torchrun`, then 2 nodes, before scaling up.

---

## C.12 Good habits for cluster work

- **Make jobs restartable**: checkpoint every N minutes and on the pre-timeout signal, and resume automatically from the latest checkpoint (keep the last two in case one is corrupted mid-write; write to a temporary name and rename atomically).
- **Stage data**: copy datasets to node-local storage at job start (`$TMPDIR` or a site-specific local scratch) when the shared filesystem is slow; write outputs to project storage.
- **Right-size requests**: request the GPUs, cores and memory you actually use (check with `sacct` after a test run). Smaller requests start sooner and leave room for others.
- **One experiment, one directory**: config, environment lock file, git commit hash, logs, checkpoints and the exact job script, together ([Chapter 31](../chapters/31-research-engineering.md)).
- **Job arrays for sweeps**: hyperparameter sweeps and independent seeds map naturally onto `--array`, with `SLURM_ARRAY_TASK_ID` selecting the configuration; cap concurrency with `--array=0-99%10`.
- **Containers for reproducibility**: a `.sif` image plus a lock file reproduces the software stack years later, even after the cluster's modules change.
- **Be a good neighbour**: do not run heavy computations on login nodes, release interactive allocations when done, and avoid flooding shared filesystems with millions of small files.

With these pieces in place, every example in this course, from the single-GPU training loops of Part II to the distributed jobs of [Chapter 24](../chapters/24-distributed-training.md), runs the same way on your laptop, a cloud machine or a large cluster.
