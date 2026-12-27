# PyTorch — From Tensors to Research

**🌐 Website: <https://gokaran-shukla.github.io/pytorch-course/>**

An exhaustive, self-contained PyTorch course: from your first tensor to research-level models, performance engineering, distributed training, custom kernels, deployment, and PyTorch for physics, chemistry and materials science.

**35 chapters in six parts, three appendices, about 780,000 words.**

* **Tutorials that go to the bottom:** storage and strides, the autograd engine, optimizer state, DataLoader workers, the compiler stack, with code for every concept.
* **About 1,200 runnable code blocks**, each executed on CPU while the course was written, each followed by a "What you should see" paragraph quoting the real output.
* **463 exercises with full solutions**, graded ★ to ★★★, with complete code and line-by-line explanations.
* **3,200 quiz questions, exactly 100 for each of Chapters 1 to 32**, single-answer and multiple-answer on every concept, each answer explained option by option.
* **120 projects** and a research-frontier table in every chapter, plus **12 capstones**.

---

## Twenty books, one course

The course merges what twenty books and official guides teach, chapter by chapter: Stevens and others, Raschka and others, *Dive into Deep Learning*, Prince, Howard and Gugger, Goodfellow and others, Raschka's *Build a Large Language Model*, Tunstall and others, Foster, Murphy, Hamilton, Lapan, Pointer, Papa, Raff, Ayyadevara and Reddy, Rao and McMahan, White, Bekman, and the PyTorch documentation. Each chapter begins in plain words and ends with a comparison: what the books agree on, what each one adds, and where they differ. The [book map](https://gokaran-shukla.github.io/pytorch-course/book-map/) shows where their chapters are taught, and the [glossary](https://gokaran-shukla.github.io/pytorch-course/glossary/) explains the words.

The texts are original. The books were used through their tables of contents, and nothing is copied from them. The sources of this layer are plain files in `course/`, added to the pages by `tools/mkbook.py`.

## Read it

**Read online:** **<https://gokaran-shukla.github.io/pytorch-course/>**

To read it locally with search and rendered equations:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdocs serve           # http://127.0.0.1:8000
```

Or read the Markdown directly: start with [`docs/index.md`](docs/index.md), then [`docs/syllabus.md`](docs/syllabus.md) and [`docs/how-to-use.md`](docs/how-to-use.md).

---

## Run the code

Every checked block needs only PyTorch 2.x, NumPy, SciPy and Matplotlib, runs on a CPU, and downloads nothing.

```bash
pip install -r requirements.txt
python tools/check_code.py docs/chapters -j 4                       # run every block
python tools/check_code.py docs/chapters/04-autograd-basics.md      # run one chapter
```

Blocks marked `# gpu-only` need an NVIDIA GPU and always sit next to a CPU version; blocks marked `# no-check` are fragments or need an optional package (torchvision, onnx and similar).

---

## Contents

| Part | Chapters | Topics |
|---|---|---|
| I — Tensors and automatic differentiation | 1–6 | setup, tensors, memory layout, broadcasting, einsum, autograd, `torch.func`, custom gradients, numerics, linear algebra, FFT |
| II — Building and training models | 7–12 | `nn.Module`, losses, optimizers from scratch, data pipelines, the training loop, initialization, normalization, regularization, debugging, profiling |
| III — Architectures | 13–22 | CNNs, RNNs, transformers, GPT from scratch, GNNs, VAEs, GANs, normalizing flows, diffusion, flow matching, self-supervision, LoRA, reinforcement learning |
| IV — Performance, scale and deployment | 23–26 | `torch.compile`, mixed precision, CUDA semantics, DDP, FSDP, C++/CUDA/Triton extensions, custom ops, export, quantization, serving |
| V — PyTorch for science and research | 27–32 | PINNs, neural operators, interatomic potentials, neural quantum states, differentiable tight-binding, uncertainty, research engineering, capstones |
| Appendices | A–C | API cheat sheet, error catalogue, GPUs and clusters |

Each chapter's quiz is in [`docs/quizzes/`](docs/quizzes/).

---

## Author

Gokaran Shukla — [ORCID 0000-0001-9332-3332](https://orcid.org/0000-0001-9332-3332) · [GitHub](https://github.com/Gokaran-Shukla) · gokaran.shukla@gmail.com

## License

MIT — see [`LICENSE`](LICENSE). If you use the course, please cite it using [`CITATION.cff`](CITATION.cff).
