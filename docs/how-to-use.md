# How to use this course

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

## The shape of every chapter

1. **Learning outcomes and prerequisites.** Read them first; they tell you what you should be able to do at the end and which earlier chapters you need.
2. **Concept sections.** Each one explains a concept from first principles, shows runnable code, and ends with the pitfalls people actually hit. Run the code. Change it. Break it on purpose.
3. **"What you should see".** Under every code block is a description of the output it printed when the course was written. If your numbers differ a lot, find out why before moving on: that is usually where the learning is. Timings are machine-dependent and are labelled as such.
4. **Worked examples.** Longer end-to-end problems, solved and explained.
5. **Exercises with full solutions.** Graded ★ (a few minutes), ★★ (an hour), ★★★ (an evening or more). Attempt each one before you open its solution. The solutions are complete runnable programs with a line-by-line explanation.
6. **Projects.** Open-ended, sized for days or weeks, several with a science angle. They are the bridge from exercises to research.
7. **Research frontier.** Open problems close to the chapter, a concrete line of attack for each, and the venues where such work is published.
8. **Quiz.** Exactly 100 questions on a separate page, covering every concept of the chapter with both single-answer and multiple-answer questions.

## How to take the quizzes

* **Single** questions have exactly one correct option. **Multiple** questions ("select all that apply") can have one, several or all options correct.
* Write your answers down before you open any explanation. Then mark the whole quiz.
* Read the explanation even for questions you got right: each one explains every option, and the explanations for the wrong options are often where the subtle points are.
* Each quiz ends with a score guide. A score below about 70 is a signal to reread the chapter sections the missed questions came from; every quiz part is named after its section.

## Running the code

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # PyTorch 2.x, NumPy, SciPy, Matplotlib, MkDocs
python tools/check_code.py docs/chapters                          # run every checked block
python tools/check_code.py docs/chapters/04-autograd-basics.md    # run one chapter
python tools/check_code.py docs/chapters -j 4                     # four blocks at a time
```

Each code block is self-contained: copy it into a file or a notebook cell and run it. Blocks marked `# gpu-only` need an NVIDIA GPU; blocks marked `# no-check` are fragments or need a package the course does not require (for example torchvision or onnx). Every other block runs on a CPU in seconds to a minute or two. Many training blocks call `torch.set_num_threads(1)` so that results and run times are stable on shared machines; you can remove that line on your own computer.

To read the course locally with search and rendered equations:

```bash
mkdocs serve      # then open http://127.0.0.1:8000
```

## If you get stuck

* [Appendix B](appendices/b-error-catalogue.md) lists the common errors and silent bugs with a minimal reproducer and the fix for each.
* [Chapter 12](chapters/12-debugging-profiling.md) is a systematic method for finding out why training fails.
* [Appendix A](appendices/a-tensor-api-cheatsheet.md) is a one-page reminder of the API.
