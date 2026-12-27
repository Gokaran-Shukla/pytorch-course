# Syllabus and learning paths

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

The course has 35 chapters in six parts and three appendices. Each of Chapters 1 to 32 has a companion quiz of exactly 100 questions.

## Part I — Tensors and automatic differentiation

How PyTorch represents numbers and computes derivatives: the foundation everything else stands on.

| Chapter | What it covers | Quiz |
|---|---|---|
| [1. Getting started with PyTorch](chapters/01-getting-started.md) | the PyTorch ecosystem, install (CPU/CUDA/MPS, conda/pip, clusters), first model, how to read the docs, mental model of eager execution | [100 questions](quizzes/01-getting-started-quiz.md) |
| [2. Tensors I: creation, dtypes, devices, shapes and indexing](chapters/02-tensors-basics.md) | creation, dtypes, devices, shapes, indexing/slicing, conversion to/from NumPy, printing, type promotion | [100 questions](quizzes/02-tensors-basics-quiz.md) |
| [3. Tensors II: broadcasting, memory layout, views, in-place operations, gather/scatter and einsum](chapters/03-tensors-advanced.md) | broadcasting rules, views vs copies, strides & contiguity, storage, in-place ops & version counters, advanced indexing, gather/scatter, einsum, memory formats | [100 questions](quizzes/03-tensors-advanced-quiz.md) |
| [4. Autograd I: computational graphs and gradients](chapters/04-autograd-basics.md) | computational graphs, requires_grad, backward, leaf tensors, grad accumulation, retain_graph, no_grad/inference_mode, detach, hooks on tensors | [100 questions](quizzes/04-autograd-basics-quiz.md) |
| [5. Autograd II: higher-order derivatives, torch.func and custom gradients](chapters/05-autograd-advanced.md) | higher-order gradients, Jacobians/Hessians, torch.func (grad, vmap, jacrev, jacfwd, jvp, vjp, functional_call), custom autograd.Function, gradcheck, checkpointing | [100 questions](quizzes/05-autograd-advanced-quiz.md) |
| [6. Numerics in PyTorch: precision, stability, linear algebra, FFT, randomness and sparsity](chapters/06-numerics-linalg.md) | torch.linalg, FFT, complex tensors, random number generation & reproducibility, floating point precision (fp32/fp16/bf16/fp64), numerical stability (logsumexp etc.), sparse tensors | [100 questions](quizzes/06-numerics-linalg-quiz.md) |

## Part II — Building and training models

Modules, losses, optimizers, data, the training loop, and how to find out why training fails.

| Chapter | What it covers | Quiz |
|---|---|---|
| [7. nn.Module in depth](chapters/07-nn-module.md) | parameters, buffers, submodules, ModuleList/Dict, state_dict, hooks (forward/backward/pre), parametrizations, apply/init, train/eval | [100 questions](quizzes/07-nn-module-quiz.md) |
| [8. Losses and optimizers](chapters/08-losses-optimizers.md) | every common loss and its math, writing SGD/momentum/Nesterov/Adam/AdamW from scratch, torch.optim internals, param groups, LR schedulers, gradient clipping | [100 questions](quizzes/08-losses-optimizers-quiz.md) |
| [9. Data pipelines](chapters/09-data-pipelines.md) | Dataset/IterableDataset, DataLoader, samplers, collate_fn, workers & pinning, transforms, sharding, handling imbalanced/variable-length data | [100 questions](quizzes/09-data-pipelines-quiz.md) |
| [10. The training loop done right](chapters/10-training-loop.md) | train/val/test, metrics, checkpointing & resuming, early stopping, logging, reproducibility, gradient accumulation, a reusable Trainer | [100 questions](quizzes/10-training-loop-quiz.md) |
| [11. Initialization, normalization and regularization](chapters/11-init-norm-regularization.md) | Initialization (Xavier/Kaiming, derivations), normalization (BatchNorm, LayerNorm, GroupNorm, RMSNorm), regularization (dropout, weight decay, label smoothing, augmentation, EMA) | [100 questions](quizzes/11-init-norm-regularization-quiz.md) |
| [12. Debugging and profiling](chapters/12-debugging-profiling.md) | shape bugs, overfit-one-batch, NaN hunting, anomaly detection, gradient flow inspection, torch.profiler, memory leaks, common silent bugs | [100 questions](quizzes/12-debugging-profiling-quiz.md) |

## Part III — Architectures

Every major model family built from scratch: CNNs, RNNs, transformers, language models, GNNs, VAEs, GANs, flows, diffusion, self-supervision and RL.

| Chapter | What it covers | Quiz |
|---|---|---|
| [13. Convolutional networks](chapters/13-cnns.md) | conv mechanics (padding/stride/dilation/groups), pooling, receptive fields, ResNet from scratch, depthwise/separable convs, transfer learning | [100 questions](quizzes/13-cnns-quiz.md) |
| [14. Recurrent networks](chapters/14-rnns.md) | RNN/LSTM/GRU internals, packing variable lengths, bidirectional, seq2seq, teacher forcing, time-series forecasting | [100 questions](quizzes/14-rnns-quiz.md) |
| [15. Attention and transformers from scratch](chapters/15-attention-transformers.md) | scaled dot-product attention, MHA, masks, positional encodings (sinusoidal, RoPE), encoder/decoder blocks, F.scaled_dot_product_attention, nn.Transformer | [100 questions](quizzes/15-attention-transformers-quiz.md) |
| [16. Language modelling](chapters/16-language-models.md) | tokenization (char/BPE from scratch), GPT from scratch, training, sampling (temperature/top-k/top-p), KV cache, scaling considerations | [100 questions](quizzes/16-language-models-quiz.md) |
| [17. Graph neural networks](chapters/17-graph-neural-networks.md) | message passing with scatter/index_add, GCN/GAT/GIN, batching graphs, E(3)-equivariant layers, crystals & molecules | [100 questions](quizzes/17-graph-neural-networks-quiz.md) |
| [18. Autoencoders and variational autoencoders](chapters/18-autoencoders-vaes.md) | AE, denoising, VAE (ELBO, reparameterization), beta-VAE, conditional VAE, latent space analysis | [100 questions](quizzes/18-autoencoders-vaes-quiz.md) |
| [19. GANs and normalizing flows](chapters/19-gans-flows.md) | GAN training dynamics, DCGAN, WGAN-GP, mode collapse; flows (RealNVP, coupling layers, log-det) | [100 questions](quizzes/19-gans-flows-quiz.md) |
| [20. Diffusion models and flow matching](chapters/20-diffusion-flow-matching.md) | DDPM, score matching, samplers (DDIM), classifier-free guidance, flow matching / rectified flow | [100 questions](quizzes/20-diffusion-flow-matching-quiz.md) |
| [21. Self-supervised learning and fine-tuning](chapters/21-self-supervised-finetuning.md) | contrastive (SimCLR/InfoNCE), BYOL-style, masked modelling, transfer learning, LoRA from scratch, parameter-efficient fine-tuning | [100 questions](quizzes/21-self-supervised-finetuning-quiz.md) |
| [22. Reinforcement learning in PyTorch](chapters/22-reinforcement-learning.md) | REINFORCE, actor-critic, DQN, PPO, with small custom environments (no gym) | [100 questions](quizzes/22-reinforcement-learning-quiz.md) |

## Part IV — Performance, scale and deployment

Making models fast, training them on many devices, writing your own kernels, and shipping them.

| Chapter | What it covers | Quiz |
|---|---|---|
| [23. Performance](chapters/23-performance.md) | torch.compile (dynamo/inductor, graph breaks), mixed precision (autocast, GradScaler, bf16), memory (activation checkpointing), CUDA semantics (async, streams, sync), benchmarking correctly | [100 questions](quizzes/23-performance-quiz.md) |
| [24. Distributed training](chapters/24-distributed-training.md) | torch.distributed, process groups, collectives, DDP, FSDP/FSDP2 concepts, torchrun, tensor/pipeline parallel concepts (CPU gloo demos) | [100 questions](quizzes/24-distributed-training-quiz.md) |
| [25. Custom operators and extensions](chapters/25-custom-ops-extensions.md) | C++ extensions, CUDA kernels, Triton kernels, torch.library custom ops, registering with autograd & compile | [100 questions](quizzes/25-custom-ops-extensions-quiz.md) |
| [26. Deployment](chapters/26-deployment.md) | saving/loading, TorchScript (legacy), torch.export, ONNX, quantization (dynamic/static/QAT), pruning, serving, mobile/edge | [100 questions](quizzes/26-deployment-quiz.md) |

## Part V — PyTorch for science and research

Physics-informed learning, neural operators, interatomic potentials, neural quantum states, differentiable physics, uncertainty, research engineering and capstones.

| Chapter | What it covers | Quiz |
|---|---|---|
| [27. Physics-informed neural networks and neural operators](chapters/27-physics-informed-operators.md) | PINNs (autograd PDE residuals), DeepONet, Fourier Neural Operator, solving PDEs | [100 questions](quizzes/27-physics-informed-operators-quiz.md) |
| [28. Machine-learned interatomic potentials](chapters/28-ml-interatomic-potentials.md) | descriptors, Behler-Parrinello nets, forces/stress via autograd, message-passing potentials, energy+force training, MD with a learned potential | [100 questions](quizzes/28-ml-interatomic-potentials-quiz.md) |
| [29. Neural quantum states and differentiable physics](chapters/29-quantum-differentiable-physics.md) | VMC for spin models with complex/positive NQS, differentiable tight-binding (bands, Berry curvature), differentiable simulation & inverse design | [100 questions](quizzes/29-quantum-differentiable-physics-quiz.md) |
| [30. Uncertainty and Bayesian deep learning](chapters/30-uncertainty-bayesian.md) | MC dropout, deep ensembles, Laplace approximation, SWAG, calibration, conformal prediction, Bayesian NNs with variational inference | [100 questions](quizzes/30-uncertainty-bayesian-quiz.md) |
| [31. Research engineering with PyTorch](chapters/31-research-engineering.md) | reimplementing papers, experiment configs, ablations & statistics, seeds, codebase layout, testing ML code, experiment tracking, writing up | [100 questions](quizzes/31-research-engineering-quiz.md) |
| [32. Capstone projects](chapters/32-capstones.md) | 10–12 multi-week projects tying the course together (with milestones, evaluation and stretch goals) | [100 questions](quizzes/32-capstones-quiz.md) |

## Part VI — More from the books

These chapters fill the gaps that appeared when the course was compared, chapter by chapter, with twenty books and guides. They can be read in any order after Part III.

| Ch. | Title | Core content |
|---|---|---|
| 33 | Object detection and segmentation | IoU, NMS, anchors and centres, focal loss, a detector from scratch, average precision, DETR matching, Dice loss |
| 34 | Tables and recommendations | Embeddings for categories, periodic features, matrix factorisation, BPR, in-batch softmax with popularity correction, factorisation machines, retrieval and ranking |
| 35 | Sound: from waves to words | Sampling and aliasing, STFT, mel filters, SpecAugment, classifiers on waves and spectrograms, CTC |

## Appendices

| Appendix | What it covers |
|---|---|
| [A. Tensor and nn API cheat sheet](appendices/a-tensor-api-cheatsheet.md) | The API surface in tables, one line per call, with an example |
| [B. Common errors and silent bugs](appendices/b-error-catalogue.md) | Each error with a minimal reproducer, the cause and the fix |
| [C. GPUs, clusters, environments and containers](appendices/c-gpu-cluster-setup.md) | CUDA versions, the right wheel, SLURM job scripts, containers, cluster failures |

## Learning paths

Pick the path that matches what you want to do. Chapters not on your path are still worth reading later; the links inside each chapter tell you what it depends on.

| Path | Chapters | For whom |
|---|---|---|
| **Core practitioner** | 1–13, 15, 30 | You want to train and debug models confidently |
| **Deep learning engineer** | Core + 14–16, 21, 23–26, 31 | You want to build, speed up and ship models |
| **Generative modelling** | Core + 16, 18–21 | Language models, VAEs, GANs, flows, diffusion, flow matching |
| **Scientific machine learning** | Core + 5, 6, 17, 27–30, 32 | Physics, chemistry and materials with PyTorch |
| **Research scientist** | All, in order | You want to reimplement papers and produce new results |

## Suggested pace

Each chapter is roughly a week of part-time study if you run every code block, do the exercises before reading the solutions, and take the quiz. At that pace the whole course is about eight months; the core practitioner path is about three months.
