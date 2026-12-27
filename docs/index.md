# PyTorch — From Tensors to Research

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

An exhaustive, self-contained PyTorch course: from your first tensor to research-level models, performance engineering, distributed training, custom kernels, deployment, and PyTorch for physics, chemistry and materials science.

It is written to take a reader who knows Python and leave them able to read any PyTorch codebase, reimplement a paper from scratch, find out why a model is not training, make it fast, and use PyTorch as a tool for new science.

[Start with the syllabus](syllabus.md){ .md-button .md-button--primary }
[How to use this course](how-to-use.md){ .md-button }
[All quizzes](quizzes/index.md){ .md-button }

---

## What is here

**35 chapters in six parts, three appendices, about 780,000 words.**

* **Tutorials that go to the bottom.** Each chapter explains what PyTorch does, why, and what happens inside: storage and strides, the autograd engine, the optimizer state, the DataLoader worker model, the compiler stack. Every concept comes with code you can run.
* **About 1,200 runnable code blocks**, every one executed on CPU while the course was written. Under each block, a "What you should see" paragraph quotes the numbers the code actually printed, including the results that disappoint.
* **463 exercises with full solutions.** Graded ★ to ★★★, each with complete runnable code and a line-by-line explanation.
* **3,200 quiz questions, exactly 100 for each of Chapters 1 to 32.** Every concept gets both single-answer and multiple-answer questions. Every answer explains why the right options are right and why each wrong option is wrong.
* **126 projects**, many with a physics, chemistry or materials angle, and a research-frontier table per chapter with open problems, a line of attack and target venues.
* **Twelve capstones** in Chapter 32, each a multi-week project with milestones, starter code and a reference solution sketch.

---

<!-- books -->

---

## The six parts

| Part | Chapters | What you get |
|---|---|---|
| **I — Tensors and automatic differentiation** | 1–6 | Setup, tensors and their memory model, broadcasting, einsum, autograd from the graph up, `torch.func`, custom gradients, numerics, linear algebra, FFT, precision |
| **II — Building and training models** | 7–12 | `nn.Module` in depth, every common loss, optimizers written from scratch, data pipelines, a training loop done right, initialization, normalization, regularization, debugging and profiling |
| **III — Architectures** | 13–22 | CNNs, RNNs, attention and transformers, GPT from scratch, graph neural networks, autoencoders and VAEs, GANs and normalizing flows, diffusion and flow matching, self-supervised learning and LoRA, reinforcement learning |
| **IV — Performance, scale and deployment** | 23–26 | `torch.compile`, mixed precision, memory, CUDA semantics, distributed training (DDP, FSDP), C++/CUDA/Triton extensions and custom ops, export, quantization and serving |
| **V — PyTorch for science and research** | 27–32 | PINNs and neural operators, machine-learned interatomic potentials, neural quantum states and differentiable tight-binding, uncertainty and Bayesian deep learning, research engineering, capstones |
| **VI — More from the books** | 33–35 | Object detection and segmentation, tables and recommendations, sound and speech |

---

## Requirements

Python 3.10 or newer, PyTorch 2.x, NumPy, SciPy and Matplotlib. A laptop CPU runs every checked block; GPU-only material is marked as such and always comes with a CPU version next to it. See [Chapter 1](chapters/01-getting-started.md) for installation and [Appendix C](appendices/c-gpu-cluster-setup.md) for GPUs and clusters.

## License

Text and code are released under the MIT License. Copyright © 2026 Gokaran Shukla.
