# Chapter 26 quiz — Deployment

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions on [Chapter 26](../chapters/26-deployment.md), grouped by concept. "Single" questions have exactly one correct option; "multiple" questions have one or more correct options, and you must select all of them. Answer before opening the explanation: each one explains why every option is right or wrong. Outputs quoted in questions were produced with PyTorch 2.x on CPU.

## Part A — Deployment targets and artefacts (Q1–Q8)

**Q1 (single).** A C++ molecular-dynamics code must call a trained PyTorch model at every time step, on a machine where embedding a Python interpreter is not allowed. Which artefact fits best?

- (A) A `state_dict` file
- (B) A whole-model pickle made with `torch.save(model)`
- (C) An AOTInductor package loaded with `AOTIModelPackageLoader`
- (D) A Jupyter notebook

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** AOTInductor compiles an `ExportedProgram` ahead of time into a shared library plus weights, loadable from C++ without Python.

- (A) A state dict holds only tensors; something must still provide the computation (the Python class).
- (B) Unpickling needs Python and the original code.
- (C) Correct.
- (D) Not a deployment artefact.

</details>

**Q2 (multiple — select all that apply).** Which artefacts can run without a Python interpreter at inference time?

- (A) AOTInductor package
- (B) ONNX file run by ONNX Runtime
- (C) ExecuTorch `.pte` program
- (D) `state_dict` `.pt` file with your `nn.Module` class
- (E) TorchScript file loaded with LibTorch's `torch::jit::load` (on builds that still ship TorchScript)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: C++ loader available.
- (B) Correct: ONNX Runtime has C/C++/C#/Java/JS APIs.
- (C) Correct: the ExecuTorch C++ runtime.
- (D) Wrong: the computation lives in your Python class.
- (E) Correct, historically the main route; deprecated now.

</details>

**Q3 (single).** What is the general principle running through the chapter's choice of artefacts?

- (A) Always ship the training notebook
- (B) Separate weights from code; when you must ship computation, ship a captured graph rather than a Python pickle
- (C) Always convert to ONNX
- (D) Always quantize to int4

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not reproducible or safe.
- (B) Correct.
- (C) ONNX is one option for cross-framework targets, not a universal rule.
- (D) Quantization is a trade-off, not a default.

</details>

**Q4 (multiple — select all that apply).** Which questions should drive the choice of deployment artefact?

- (A) Is Python available at run time?
- (B) What hardware (server GPU, CPU, phone NPU) runs the model?
- (C) Must the artefact load after future PyTorch upgrades?
- (D) Will files come from untrusted sources?
- (E) Which optimizer was used for training?

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct: runtime, hardware, stability and trust are the chapter's constraint list.
- (E) Wrong: the optimizer does not affect inference artefacts.

</details>

**Q5 (multiple — select all that apply).** Which are genuine problems with `torch.save(model)` (pickling the whole module)?

- (A) The file stores a reference to the model class by import path, so renaming or moving the class breaks loading
- (B) Loading it requires `weights_only=False`, which is unsafe for files you did not create
- (C) The parameters are not saved
- (D) Loading requires the same code base to be importable
- (E) It only works for models on GPUs

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: pickle records classes by module path.
- (B) Correct: arbitrary classes are not on the safe allowlist.
- (C) Wrong: the parameters are inside the pickled module.
- (D) Correct: unpickling imports the class.
- (E) Wrong: device is irrelevant.

</details>

**Q6 (single).** Which artefact is the intended input of ExecuTorch's lowering pipeline?

- (A) A TorchScript module
- (B) An `ExportedProgram` from `torch.export`
- (C) An ONNX file
- (D) A state dict

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `torch.export` → `to_edge` → delegation → `to_executorch`.

- (A) TorchScript fed the deprecated lite interpreter, not ExecuTorch.
- (B) Correct.
- (C) ONNX goes to ONNX runtimes.
- (D) A state dict has no graph.

</details>

**Q7 (multiple — select all that apply).** In current PyTorch 2.x, which statements about TorchScript are true?

- (A) It was deprecated in favour of `torch.export` and `torch.compile`
- (B) The newest builds no longer ship `torch.jit.script` and `torch.jit.trace`
- (C) It is the recommended route for new mobile apps
- (D) Old TorchScript files need a PyTorch/LibTorch build that still contains the TorchScript runtime
- (E) The modern replacement for `torch.jit.save` is `torch.export.save`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) Correct: deprecated in 2.5.
- (B) Correct: on the build used for the course, `hasattr(torch.jit, "script")` printed `False`.
- (C) Wrong: ExecuTorch replaces the lite interpreter.
- (D) Correct.
- (E) Correct.

</details>

**Q8 (single).** For browser deployment, the chapter suggests which route?

- (A) TorchScript in WebAssembly
- (B) ONNX + ONNX Runtime Web (WebAssembly/WebGPU)
- (C) AOTInductor packages
- (D) Pickled models served as static files

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not a supported path.
- (B) Correct.
- (C) Native shared libraries do not run in browsers.
- (D) Browsers cannot unpickle PyTorch models.

</details>

## Part B — `state_dict`, `torch.save` and `load_state_dict` (Q9–Q18)

**Q9 (single).** For `nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))`, what are the state-dict keys?

- (A) `['0.weight', '0.bias', '1.weight', '1.bias']`
- (B) `['0.weight', '0.bias', '2.weight', '2.bias']`
- (C) `['weight', 'bias']`
- (D) `['linear1.weight', 'linear1.bias', 'linear2.weight', 'linear2.bias']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Keys are the submodule names (indices in a `Sequential`); the ReLU at index 1 has no parameters.

- (A) Index 1 is the ReLU.
- (B) Correct.
- (C) Missing prefixes.
- (D) `Sequential` uses indices, not names.

</details>

**Q10 (single).** A checkpoint has `2.weight` of shape `(2, 8)`; you load it into a model whose layer has shape `(3, 8)` with `strict=False`. What happens?

- (A) The mismatched tensor is skipped and reported in `unexpected_keys`
- (B) `RuntimeError: ... size mismatch for 2.weight ...`
- (C) The tensor is padded with zeros
- (D) The first two rows are copied

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `strict=False` relaxes *name* matching only; shape mismatches still raise.

- (A) Only unknown names go to `unexpected_keys`.
- (B) Correct.
- (C), (D) No silent reshaping.

</details>

**Q11 (single).** `nn.Sequential(nn.Linear(4, 8)).load_state_dict(sd, strict=False)` with the 4-key `sd` from Q9 returns:

- (A) `<All keys matched successfully>`
- (B) `_IncompatibleKeys(missing_keys=[], unexpected_keys=['2.weight', '2.bias'])`
- (C) `_IncompatibleKeys(missing_keys=['2.weight', '2.bias'], unexpected_keys=[])`
- (D) A `RuntimeError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The small model has only `0.weight`/`0.bias`; the checkpoint's extra keys are *unexpected*.

- (A) Not all keys matched.
- (B) Correct.
- (C) Reversed: nothing is missing from the model's point of view.
- (D) `strict=False` turns this into a report.

</details>

**Q12 (multiple — select all that apply).** What should a resumable training checkpoint contain?

- (A) The model's `state_dict`
- (B) The optimizer's `state_dict` (e.g. Adam moments)
- (C) The step/epoch counter and scheduler state
- (D) The configuration (as a plain dict)
- (E) The Python source of `torch.optim.Adam`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** Exercise 26.1 showed that restoring model *and* optimizer gives bit-identical continued training.

- (A)–(D) Correct.
- (E) Library code is not part of a checkpoint.

</details>

**Q13 (single).** Why did resuming from a checkpoint in Exercise 26.1 give *identical* weights to uninterrupted training?

- (A) Because Adam has no state
- (B) Because the optimizer state was restored and training was full-batch, with no data randomness
- (C) Because `torch.load` sets the random seed
- (D) It would not; results always differ slightly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Adam has per-parameter state; restoring it was essential.
- (B) Correct.
- (C) `torch.load` does not touch RNG state.
- (D) The exercise printed `identical weights: True`.

</details>

**Q14 (single).** A checkpoint saved from `DistributedDataParallel` has keys like `module.fc.weight`. The cleanest fix when loading into a plain model is:

- (A) `load_state_dict(sd, strict=False)`
- (B) `torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(sd, "module.")`
- (C) Wrap the plain model in `DataParallel` just to load
- (D) Rename the model's parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It strips the prefix in place.

- (A) Would load *nothing* and only report every key as unexpected/missing.
- (B) Correct.
- (C) A hack that adds a wrapper you do not want.
- (D) Parameter names come from module structure.

</details>

**Q15 (single).** What prefix do state-dict keys of a `torch.compile`d module carry?

- (A) `compiled.`
- (B) `_orig_mod.`
- (C) `module.`
- (D) none

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The compiled wrapper stores the original module as `_orig_mod` (Exercise 26.2 printed `_orig_mod.0.weight`).

- (A) Not used.
- (B) Correct.
- (C) That is DDP/DataParallel.
- (D) There is a prefix.

</details>

**Q16 (single).** You save `big[:10]` where `big` has $10^6$ float32 elements. The file is about:

- (A) 40 bytes plus overhead
- (B) 4 MB, because the view's whole storage is saved
- (C) 0 bytes; views cannot be saved
- (D) 400 kB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `torch.save` serialises storages; Exercise 26.3 measured 4,001,577 bytes for the view versus 1,577 for a clone.

- (A) That is the clone.
- (B) Correct.
- (C) Views can be saved.
- (D) No.

</details>

**Q17 (multiple — select all that apply).** Which are true about `load_state_dict`?

- (A) By default it copies values into the existing parameters
- (B) It returns a named tuple of missing and unexpected keys
- (C) Without `assign=True` it casts values to the existing parameters' dtype
- (D) With `assign=True` the module adopts the loaded tensors (keeping their dtype and device)
- (E) It also restores the optimizer state

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct.
- (C) Correct: a copy into an existing float32 parameter converts.
- (D) Correct: essential for meta-device models.
- (E) Wrong: optimizers have their own `load_state_dict`.

</details>

**Q18 (multiple — select all that apply).** Which practices keep preprocessing (e.g. input normalisation) consistent between training and serving?

- (A) Storing normalisation constants as registered buffers of the model, so they travel with the state dict and the exported graph
- (B) Re-implementing preprocessing on the device and checking it with golden inputs and outputs
- (C) Hard-coding the constants in the client application without versioning
- (D) Versioning the preprocessing code together with the model artefact

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: Worked example 26.1 put the mean and std into buffers; the exported program then contains the normalisation.
- (B) Correct: golden tests catch mismatches.
- (C) Wrong: unversioned copies drift out of sync with the weights.
- (D) Correct.

</details>

## Part C — `weights_only` and safe loading (Q19–Q26)

**Q19 (single).** Since PyTorch 2.6, what is the default of `weights_only` in `torch.load`?

- (A) `False`
- (B) `True`
- (C) It depends on the file extension
- (D) There is no such argument

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That was the old default.
- (B) Correct.
- (C) Extensions are irrelevant.
- (D) It exists.

</details>

**Q20 (single).** Why can unpickling an untrusted file execute arbitrary code?

- (A) Pickle files contain compiled machine code
- (B) A pickle can instruct the loader to call any importable function with any arguments (e.g. via `__reduce__`)
- (C) PyTorch runs `exec` on every loaded tensor
- (D) It cannot; pickle is safe

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter's `Evil.__reduce__` made `torch.load(..., weights_only=False)` call `print`.

- (A) No machine code is involved.
- (B) Correct.
- (C) No.
- (D) Demonstrably false.

</details>

**Q21 (multiple — select all that apply).** What did the chapter's `Evil` payload demonstrate?

- (A) With the default `weights_only=True`, loading raised `UnpicklingError` mentioning an unsupported global
- (B) With `weights_only=False`, the payload's function ran during `torch.load`
- (C) The tensors in the same file were corrupted
- (D) The payload could equally have been a harmful function call
- (E) Saving such an object raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: "!!! arbitrary code ran during torch.load !!!".
- (C) Wrong: the file was valid.
- (D) Correct: that is the danger.
- (E) Wrong: saving works; the danger is at load time.

</details>

**Q22 (single).** A checkpoint contains an instance of your dataclass `ModelConfig`. `torch.load(path)` fails. The *safe* fix is:

- (A) `torch.load(path, weights_only=False)`
- (B) `with torch.serialization.safe_globals([ModelConfig]): torch.load(path)`
- (C) Rename the file to `.pkl`
- (D) Upgrade NumPy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** It allowlists exactly that class.

- (A) Works but disables all protection.
- (B) Correct.
- (C), (D) Irrelevant.

</details>

**Q23 (multiple — select all that apply).** Which checkpoint contents load with the default `weights_only=True` and no allowlisting?

- (A) Tensors
- (B) Dicts, lists, strings, ints and floats
- (C) A `collections.OrderedDict` state dict
- (D) An instance of a user-defined dataclass
- (E) A whole `nn.Module` object

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A)–(C) Correct: the restricted unpickler supports tensors, primitive containers and state dicts.
- (D) Wrong: needs `add_safe_globals`/`safe_globals`.
- (E) Wrong: modules are arbitrary classes.

</details>

**Q24 (single).** What is the recommended way to store a model's hyperparameters in a checkpoint?

- (A) As a pickled custom class
- (B) As a plain dict (e.g. `dataclasses.asdict(cfg)`)
- (C) In the file name
- (D) Not at all

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Plain dicts load safely without allowlisting.

- (A) Requires allowlisting and ties the file to your code.
- (B) Correct.
- (C) Fragile and incomplete.
- (D) The config is needed to rebuild the model.

</details>

**Q25 (single).** What is `safetensors`?

- (A) A PyTorch dispatch key
- (B) A separate tensor file format that stores raw tensors plus a JSON header, with no executable code
- (C) A quantization scheme
- (D) A pickle protocol version

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) No.
- (B) Correct: favoured for sharing weights publicly.

</details>

**Q26 (multiple — select all that apply).** Good security practice for model files includes:

- (A) Never using `weights_only=False` on files you did not create
- (B) Preferring state dicts over pickled modules
- (C) Allowlisting only the specific classes you need
- (D) Running `torch.load` on downloaded files inside a `try` block to make it safe
- (E) Validating inputs to deployed models

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct.
- (D) Wrong: the code runs during loading; catching exceptions afterwards does not undo it.
- (E) Correct: malformed inputs can crash services or exhaust memory.

</details>

## Part D — Loading large models (Q27–Q31)

**Q27 (single).** What does `with torch.device("meta"): model = MLP()` achieve?

- (A) It allocates the parameters on the GPU
- (B) It builds the module with parameters on the meta device: no memory allocated and no random initialisation performed
- (C) It loads weights from disk
- (D) It compiles the model

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter printed `parameters live on: meta`.

- (A) No GPU involved.
- (B) Correct.
- (C) Loading comes next.
- (D) No compilation.

</details>

**Q28 (single).** After building on `meta`, why must you call `load_state_dict(sd, assign=True)` rather than the default?

- (A) The default copies into existing parameters, but meta parameters have no storage to copy into; `assign=True` makes the module adopt the loaded tensors
- (B) The default ignores buffers
- (C) `assign=True` is faster only on GPUs
- (D) It is not necessary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** After assigning, the parameters were on `cpu` with identical values.

- (A) Correct.
- (B) The default handles buffers.
- (C) Device-independent.
- (D) It is necessary in this pattern.

</details>

**Q29 (multiple — select all that apply).** What does `torch.load(path, map_location="cpu", mmap=True)` do?

- (A) Places tensors saved on any device onto the CPU
- (B) Memory-maps the file so tensor data is read lazily, page by page
- (C) Avoids reading the whole file into RAM up front
- (D) Converts tensors to float16
- (E) Disables `weights_only`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: `map_location`.
- (B), (C) Correct: `mmap=True`.
- (D) No dtype conversion.
- (E) `weights_only` stays at its default (`True`).

</details>

**Q30 (single).** A checkpoint saved on `cuda:0` must be loaded on a CPU-only machine. What do you pass?

- (A) `weights_only=False`
- (B) `map_location="cpu"`
- (C) `mmap=True`
- (D) `strict=False`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Unrelated (and unsafe).
- (B) Correct: remaps storages to the CPU.
- (C) Does not change devices.
- (D) Concerns `load_state_dict` key matching.

</details>

**Q31 (single).** The chapter's MLP had 8 layers of `Linear(1024, 1024)`. Approximately how large is its float32 checkpoint?

- (A) 4 MiB
- (B) 32 MiB
- (C) 128 MiB
- (D) 1 GiB

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $8 \times (1024^2 + 1024) \times 4$ bytes $\approx 33.6\times10^6$ bytes $= 32.0$ MiB (printed as `checkpoint size: 32.0 MiB`).

- (A) One layer.
- (B) Correct.
- (C), (D) Too large.

</details>

## Part E — TorchScript, the legacy path (Q32–Q37)

**Q32 (single).** A model's `forward` contains `if x.sum() > 0: return x * 2 else: return -x`. You trace it with a positive example and call the traced module on a negative input. Result?

- (A) Correct output `-x`
- (B) Wrong output `x * 2`: tracing baked in the branch taken for the example (with a `TracerWarning`)
- (C) An error at call time
- (D) Tracing refuses to run

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Tracing records executed operators, not control flow.

- (A) Only scripting would keep the `if`.
- (B) Correct.
- (C) No error: the silent wrong answer is the danger.
- (D) It only warns.

</details>

**Q33 (multiple — select all that apply).** Compare `torch.jit.script` and `torch.jit.trace`:

- (A) Scripting compiles the source of `forward` and preserves control flow
- (B) Tracing records the operators executed for one example input
- (C) Scripting supports arbitrary Python objects
- (D) Both produce modules that could be saved and loaded in C++ with LibTorch
- (E) Tracing raises an error on data-dependent control flow

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: only a typed static subset of Python.
- (D) Correct: `torch::jit::load`.
- (E) Wrong: it warns and bakes in a path; `torch.export` is the one that refuses.

</details>

**Q34 (single).** On the build used to test this course, what does `hasattr(torch.jit, "trace")` return?

- (A) `True`
- (B) `False`
- (C) It raises `ImportError`
- (D) It depends on whether a GPU is present

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The newest builds removed the TorchScript front-ends (`script`, `trace`, `save`, `load` all printed `False`).

- (A) True on older 2.x releases only.
- (B) Correct.
- (C) `torch.jit` still imports.
- (D) Unrelated to GPUs.

</details>

**Q35 (multiple — select all that apply).** Match the TorchScript uses with their modern replacements. Which pairs are correct?

- (A) `torch.jit.trace`/`script` → `torch.export.export`
- (B) `torch.jit.save`/`load` → `torch.export.save`/`load`
- (C) LibTorch `torch::jit::load` → AOTInductor package with `AOTIModelPackageLoader`
- (D) Mobile lite interpreter → ExecuTorch
- (E) TorchScript fuser speed-ups → `torch.onnx.export`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct per the chapter's migration table.
- (E) Wrong: speed-ups come from `torch.compile`.

</details>

**Q36 (single).** Why is the `TracerWarning` emitted during tracing easy to miss in practice?

- (A) It is printed only on GPUs
- (B) It is just a warning in the logs; the traced module still runs and silently returns wrong results for other branches
- (C) It is suppressed by default
- (D) It appears only after saving

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) No.
- (B) Correct: which is why `torch.export`'s refusal is safer.

</details>

**Q37 (single).** You maintain an old TorchScript artefact. What is the most important thing to keep for a future migration?

- (A) The TorchScript file only
- (B) The original training code and the state dict, so you can re-export with modern tools
- (C) A screenshot of the model graph
- (D) Nothing; TorchScript files are forward compatible forever

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Loading it requires a build with the TorchScript runtime.
- (B) Correct.
- (C) Not executable.
- (D) False.

</details>

## Part F — `torch.export` basics (Q38–Q47)

**Q38 (single).** What does `torch.export.export(model, (x,))` return?

- (A) A TorchScript module
- (B) An `ExportedProgram`: an FX graph of ATen ops, lifted weights, and an input/output signature
- (C) A compiled shared library
- (D) An ONNX file

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Different (legacy) system.
- (B) Correct.
- (C) That is AOTInductor's output.
- (D) ONNX export builds on export but is a separate step.

</details>

**Q39 (multiple — select all that apply).** In the printed `graph_signature` of the chapter's `Net`, which entries appeared?

- (A) `p_fc1_weight: PARAMETER target='fc1.weight'`
- (B) `b_scale: BUFFER target='scale' persistent=True`
- (C) `x: USER_INPUT`
- (D) `mul: USER_OUTPUT`
- (E) `opt_state: OPTIMIZER_STATE`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct: parameters and buffers are *lifted* to explicit graph inputs.
- (E) Wrong: optimizers are not part of a model's exported program.

</details>

**Q40 (single).** What does "lifted" mean for parameters in an exported graph?

- (A) They are converted to float64
- (B) They become explicit inputs (placeholders) of the graph, so the graph is a pure function of weights and inputs
- (C) They are removed
- (D) They are moved to the GPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The graph's `forward(self, p_fc1_weight, ..., x)` takes them as arguments.

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q41 (single).** Which ATen operator represents `nn.Linear` in the default ("training IR") exported graph?

- (A) `aten.addmm.default`
- (B) `aten.linear.default`
- (C) `aten.mm.default`
- (D) `aten.matmul.default`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The default IR keeps `aten.linear`; `run_decompositions()` lowers it to `permute` + `addmm`.

- (A) After decomposition.
- (B) Correct.
- (C), (D) Not what was printed.

</details>

**Q42 (multiple — select all that apply).** Which statements about `ep.module()` are true?

- (A) It returns a callable module that runs the exported graph
- (B) It checks input shapes against the program's constraints
- (C) Its outputs matched the eager model in the chapter
- (D) It retrains the model
- (E) It requires the original Python class to be importable

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: the guard error for batch size 5.
- (C) Correct: `matches eager: True`.
- (D) No.
- (E) Wrong: the graph carries the computation.

</details>

**Q43 (single).** You export with example shape `(3, 4)` and no `dynamic_shapes`, then call the program with `(5, 4)`. What happens?

- (A) It works; export is dynamic by default
- (B) `AssertionError | Guard failed: x.size()[0] == 3`
- (C) The input is truncated to 3 rows
- (D) It returns `None`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Dimensions are specialised to the example by default.

- (A) Wrong default.
- (B) Correct (verified message).
- (C), (D) No.

</details>

**Q44 (single).** Why does export "refuse" where tracing would "silently pick a path"?

- (A) Export runs on GPUs only
- (B) Export is designed to be sound: if it cannot capture behaviour faithfully (e.g. data-dependent branches), it raises an error
- (C) Export does not support Python `if` at all, even on shapes
- (D) Export uses a different random seed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct.
- (C) Shape-based `if`s are resolved at export time.
- (D) Irrelevant.

</details>

**Q45 (multiple — select all that apply).** Which `ExportedProgram` attributes exist and contain what?

- (A) `graph_module` — the FX GraphModule with the code
- (B) `state_dict` — the weights
- (C) `range_constraints` — allowed ranges of symbolic dimensions
- (D) `graph_signature` — roles of inputs and outputs
- (E) `optimizer` — the training optimizer

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) No such attribute.

</details>

**Q46 (multiple — select all that apply).** You export a model for inference but forgot to call `model.eval()`. Which statements are true?

- (A) Dropout is captured in the graph
- (B) BatchNorm running-statistics updates appear in the program (as buffer mutations in the signature)
- (C) Export fails with an error
- (D) The fix is to call `model.eval()` before exporting

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: training-mode dropout is part of the computation.
- (B) Correct: the graph signature lists buffer mutations.
- (C) Wrong: export usually succeeds, which is exactly the danger.
- (D) Correct.

</details>

**Q47 (multiple — select all that apply).** Which statements about `strict` in `torch.export.export` are true?

- (A) `strict=False` (the current default) traces with Python's own interpreter, running Python code normally with fake tensors
- (B) `strict=True` traces with TorchDynamo
- (C) `strict` controls whether shapes are dynamic
- (D) Python side effects (prints, appends) in `forward` run once during tracing and are absent from the graph

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Correct.
- (C) Wrong: `dynamic_shapes` does that.
- (D) Correct.

</details>

## Part G — Dynamic shapes and control flow (Q48–Q57)

**Q48 (single).** After exporting with `dynamic_shapes={"x": {0: Dim("batch", min=1, max=1024)}}`, what happens for an input with batch 2000?

- (A) It runs
- (B) `AssertionError | Guard failed: x.size()[0] <= 1024`
- (C) Only the first 1024 rows are processed
- (D) Export recompiles automatically

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Declared bounds are checked at run time.

- (A) Exceeds the max.
- (B) Correct.
- (C) No truncation.
- (D) Exported programs do not recompile.

</details>

**Q49 (single).** With `Dim.AUTO` for the batch dimension of an example of size 3, the range constraint printed was:

- (A) `VR[1, 1024]`
- (B) `VR[2, int_oo]`
- (C) `VR[0, int_oo]`
- (D) `VR[3, 3]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Automatic dynamism excludes 0 and 1, which have special broadcasting semantics and are specialised.

- (A) That was the explicit `Dim` with bounds.
- (B) Correct.
- (C) 0 and 1 are excluded.
- (D) That would be static.

</details>

**Q50 (multiple — select all that apply).** In Exercise 26.4, `x` is `(batch, seq, 8)` and the mask `m` is `(batch, seq)`. Using the *same* `Dim` objects for both inputs:

- (A) tells export that the sizes are equal
- (B) makes the program reject a mask with a different sequence length at run time
- (C) allows batch size 1 because the explicit `Dim` has `min=1`
- (D) is only a documentation hint without runtime effect
- (E) produced the guard message `m.size()[1] == x.size()[1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B) Correct.
- (C) Correct.
- (D) Wrong: it is enforced.
- (E) Correct.

</details>

**Q51 (single).** Exporting `if x.sum() > 0: return x.sin() else: return x.cos()` raises which error?

- (A) `TracerWarning`
- (B) `GuardOnDataDependentSymNode: Could not guard on data-dependent expression ...`
- (C) `TypeError`
- (D) `OpCheckError`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) TorchScript tracing's warning.
- (B) Correct.
- (C), (D) No.

</details>

**Q52 (multiple — select all that apply).** About `torch.cond(pred, true_fn, false_fn, operands)`:

- (A) `pred` is a boolean scalar tensor (or a Python bool / symbolic boolean)
- (B) Both branches are captured as subgraphs and selected at run time
- (C) Both branches must return outputs with matching metadata (shape, dtype)
- (D) It appears as a `cond` node in the exported graph
- (E) It evaluates both branches and averages them

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct: the graph listed `cond` followed by `getitem`.
- (E) Wrong: only the selected branch runs.

</details>

**Q53 (single).** A module branches on `x.shape[0] > 4` and is exported with a *static* example of size 6. What does the graph contain?

- (A) Both branches
- (B) Only `x * 2` (the branch taken), because the shape is known at export time
- (C) A `cond` node
- (D) An error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The last graph line was `mul = torch.ops.aten.mul.Tensor(x, 2)`.

- (A) Shapes are resolved statically.
- (B) Correct.
- (C) `cond` only appears if you write it.
- (D) No error.

</details>

**Q54 (single).** With the same shape branch but a *dynamic* batch dimension, what would export do?

- (A) Silently pick one branch
- (B) Add a guard on the symbolic size (or ask you to constrain the range), so the program is valid only where the chosen branch applies
- (C) Delete the branch
- (D) Convert it into `torch.cond` automatically

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Export does not silently specialise without recording a guard/constraint.
- (B) Correct.
- (C) No.
- (D) Not automatically.

</details>

**Q55 (multiple — select all that apply).** Why export with an example batch size of 2 or more rather than 1?

- (A) Sizes 0 and 1 get specialised unless marked with an explicit `Dim`
- (B) Broadcasting semantics differ for size-1 dimensions
- (C) Batch size 1 makes export slower
- (D) A size-1 example can hide shape bugs that only appear for larger batches

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) Correct.
- (C) Speed is not the issue.
- (D) Correct.

</details>

**Q56 (multiple — select all that apply).** About `torch.export.save` and `torch.export.load`:

- (A) They accept file-like objects such as `io.BytesIO` as well as paths
- (B) The file is a zip archive with a serialised graph (a versioned schema), not a Python pickle of the module
- (C) Loading requires the original `nn.Module` class to be importable
- (D) In the chapter, the reloaded program reproduced the eager outputs exactly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: Exercise 26.5 used a `BytesIO`.
- (B) Correct.
- (C) Wrong: the graph carries the computation (custom operators are the exception: their library must be imported).
- (D) Correct: `round trip exact: True`.

</details>

**Q57 (multiple — select all that apply).** Pitfalls of exported programs include:

- (A) forgetting `dynamic_shapes`, so the program only accepts the example's shape
- (B) Python side effects in `forward` not being part of the graph
- (C) a `.pt2` from a newer PyTorch possibly not loading in an older one
- (D) custom operators requiring their registering library to be imported at load time
- (E) exported programs always being slower than eager mode

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: execution speed is about the same as eager unless compiled further (e.g. AOTInductor).

</details>

## Part H — Saving exported programs, decompositions, AOTInductor and ONNX (Q58–Q65)

**Q58 (single).** What does `ep.run_decompositions()` do to `aten.linear`?

- (A) Leaves it unchanged
- (B) Lowers it to core ATen: `aten.permute` (transpose) + `aten.addmm`
- (C) Converts it to `aten.einsum`
- (D) Removes it

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The printed core ATen list was `permute, addmm, relu, permute, addmm`.

- (A) That is the training IR.
- (B) Correct.
- (C), (D) No.

</details>

**Q59 (multiple — select all that apply).** Why lower to the core ATen opset?

- (A) Backends (ExecuTorch, compilers) need to implement only about 180 core operators
- (B) It guarantees a smaller file
- (C) Composite ops (like a `CompositeImplicitAutograd` custom op) are expanded into ops the backend knows
- (D) It is required before `ep.module()` can run

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct.
- (B) Wrong: file size is about the same; graphs may even get longer.
- (C) Correct.
- (D) Wrong: the training IR runs fine.

</details>

**Q60 (single).** What does `torch._inductor.aoti_compile_and_package(ep, package_path=...)` produce?

- (A) A TorchScript file
- (B) A `.pt2` package with inductor-generated, compiled code (a shared library) and weights
- (C) An ONNX file
- (D) A Python wheel

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) No.
- (B) Correct: loaded with `aoti_load_package` (Python) or `AOTIModelPackageLoader` (C++).

</details>

**Q61 (multiple — select all that apply).** Which limitations apply to AOTInductor packages?

- (A) They are specific to the device type they were compiled for
- (B) GPU packages depend on the CUDA version and architecture
- (C) They support exactly the dynamic-shape ranges declared at export time
- (D) They require Python at inference time
- (E) Compiling them invokes a system C++ (or CUDA) compiler

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct.
- (D) Wrong: the C++ loader needs no Python.
- (E) Correct: on CPU, compilation took tens of seconds with the system compiler.

</details>

**Q62 (single).** In PyTorch 2.x, the recommended ONNX exporter is invoked as:

- (A) `torch.onnx.export(model, args, dynamo=True)`
- (B) `torch.jit.trace(model).to_onnx()`
- (C) `torch.export.to_onnx(ep)`
- (D) `onnx.from_pytorch(model)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** It builds on `torch.export` and needs the `onnx`/`onnxscript` packages.

- (B) TorchScript-based (legacy) route; not this API.
- (C), (D) Not real APIs.

</details>

**Q63 (multiple — select all that apply).** An ONNX deployment checklist includes:

- (A) a numerical parity test against eager PyTorch on many inputs
- (B) declaring dynamic axes
- (C) choosing an opset version supported by the target runtime
- (D) translations and runtime kernels for any custom operators
- (E) assuming preprocessing is embedded in the ONNX graph

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: preprocessing is usually outside the graph; ship and version it separately.

</details>

**Q64 (single).** Why does the legacy ONNX exporter (`dynamo=False`) share TorchScript tracing's main weakness?

- (A) It is based on TorchScript tracing, which bakes in the control-flow path of the example
- (B) It only supports CNNs
- (C) It cannot export weights
- (D) It requires a GPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B), (C), (D) No.
- (A) Correct; it is deprecated and unavailable on builds without TorchScript.

</details>

**Q65 (single).** When is AOTInductor most attractive compared with `torch.compile`?

- (A) During research prototyping
- (B) For C++ services without Python, or servers that must avoid JIT compile time at start-up
- (C) For training
- (D) When you need data-dependent Python control flow

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) JIT compile is more convenient there.
- (B) Correct.
- (C) AOTInductor targets inference.
- (D) Export (and hence AOTI) needs `torch.cond` for data-dependent branches.

</details>

## Part I — Quantization mathematics (Q66–Q75)

**Q66 (single).** In affine quantization $q = \mathrm{clamp}(\mathrm{round}(r/s) + z, q_{\min}, q_{\max})$, what is the role of the zero point $z$?

- (A) It makes the range symmetric
- (B) It is the integer that represents the real value 0 exactly
- (C) It sets the number of bits
- (D) It is always 128

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Symmetric quantization sets $z=0$; asymmetric uses $z \ne 0$.
- (B) Correct.
- (C) Bits are set by $q_{\min}, q_{\max}$.
- (D) It depends on the range.

</details>

**Q67 (single).** For range $[-0.5, 1.5]$ mapped to uint8 $[0, 255]$, what are $s$ and $z$?

- (A) $s = 2/255 \approx 0.007843$, $z = 64$
- (B) $s = 1.5/255$, $z = 0$
- (C) $s = 2/256$, $z = 128$
- (D) $s = 0.5/255$, $z = 64$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** $s=(1.5+0.5)/255$, $z=0-\mathrm{round}(-0.5/s)=\mathrm{round}(63.75)=64$ (Exercise 26.6).

- (B) Ignores the negative part.
- (C) Wrong denominator and zero point.
- (D) Wrong scale.

</details>

**Q68 (single).** Within the representable range, the maximum rounding error of affine quantization is:

- (A) $s$
- (B) $s/2$
- (C) $s^2$
- (D) unbounded

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Rounding to the nearest grid point is off by at most half a step.

- (A) A full step overestimates.
- (B) Correct.
- (C) Wrong units.
- (D) Only *clipping* errors are unbounded.

</details>

**Q69 (single).** With the range of Q67, the value $2.0$ is quantized and dequantized. Its error is about:

- (A) $+0.002$
- (B) $-0.004$
- (C) $-0.502$
- (D) $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** It is clipped to $q=255$, i.e. $\hat r = (255-64)s \approx 1.498$, error $\approx -0.502$.

- (A), (B) Typical in-range errors.
- (C) Correct.
- (D) Out-of-range values cannot be exact.

</details>

**Q70 (multiple — select all that apply).** A weight matrix has rows with magnitudes 0.01, 0.1, 1 and 10. Which are true?

- (A) Per-tensor symmetric int8 quantization rounds the smallest row entirely to zero
- (B) Per-channel (per-row) scales give below 1% relative error on every row
- (C) Per-tensor and per-channel give identical errors
- (D) The per-tensor scale is set by the largest row
- (E) Per-channel quantization requires a separate scale for every row

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.** The chapter printed per-tensor errors `['1.000', '0.463', '0.057', '0.005']` and per-channel `['0.008', '0.006', '0.006', '0.005']`.

- (A) Correct: 100% error.
- (B) Correct.
- (C) Wrong.
- (D) Correct.
- (E) Correct: that is the definition.

</details>

**Q71 (single).** Why is an int8 × int8 matrix product accumulated in int32?

- (A) Because int32 is faster
- (B) Each product can reach about $2^{14}$ in magnitude and many are summed, which would overflow int8/int16
- (C) To store the scale
- (D) Because GPUs lack int8 registers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The chapter's accumulator reached 143,234, far beyond int16.

- (A) Speed is not the reason.
- (B) Correct.
- (C) Scales are floats applied afterwards.
- (D) Not the reason.

</details>

**Q72 (single).** With symmetric per-channel weight scales $s_w$ and activation parameters $(s_x, z_x)$, the float output of an int8 linear layer is recovered as:

- (A) $\hat Y = (X_q - z_x)W_q^\top$
- (B) $\hat Y = s_x s_w (X_q - z_x) W_q^\top$ (one rescale per output column)
- (C) $\hat Y = X_q W_q^\top / 127$
- (D) $\hat Y = s_x (X_q W_q)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Missing the scales.
- (B) Correct.
- (C) Ignores scales and zero point.
- (D) Ignores $s_w$, $z_x$ and the transpose.

</details>

**Q73 (multiple — select all that apply).** In the chapter's int8 error-budget experiment, which observations were made?

- (A) Weight-only int8 gave about 0.4% relative error
- (B) Quantizing activations too raised the error to about 1%
- (C) Weight storage shrank from 131,072 to 33,280 bytes
- (D) The int32 accumulator overflowed
- (E) Weight-only int8 stores int8 weights and per-row float scales, dequantizing on the fly

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: `3.92e-03`.
- (B) Correct: `1.07e-02`.
- (C) Correct.
- (D) Wrong: far from $2^{31}$.
- (E) Correct.

</details>

**Q74 (single).** Activations are Gaussian with a few huge outliers (value 40). Compared with min/max calibration, a 0.1%/99.9% percentile range gives:

- (A) a coarser grid for ordinary values
- (B) a finer grid for ordinary values but large clipping errors on the outliers
- (C) zero error everywhere
- (D) the same scale

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** In Exercise 26.7 the scale shrank from 0.174 to 0.025, but the 20 clipped outliers dominated the total MSE.

- (A) Reversed.
- (B) Correct.
- (C) Impossible.
- (D) The scale changes 7×.

</details>

**Q75 (single).** Why must 0 be exactly representable in quantized activations?

- (A) Because padding and ReLU produce many exact zeros, and an offset error would bias every one of them
- (B) Because negative numbers are not allowed
- (C) To make the range symmetric
- (D) It need not be

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** The zero point guarantees $\hat r = 0$ for $r = 0$ (the chapter checked this).

- (B) Signed types allow negatives.
- (C) Asymmetric ranges still need an exact zero.
- (D) It is a design requirement.

</details>

## Part J — Quantization workflows in PyTorch (Q76–Q84)

**Q76 (multiple — select all that apply).** Which of these need representative input data before deployment?

- (A) Dynamic quantization
- (B) Static post-training quantization (for calibration)
- (C) Quantization-aware training (for training)
- (D) Casting the model to bfloat16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: activation ranges are measured on the fly per batch.
- (B) Correct: observers record activation ranges during calibration.
- (C) Correct: QAT is training.
- (D) Wrong: a dtype cast needs no data (though you should still evaluate accuracy afterwards).

</details>

**Q77 (multiple — select all that apply).** After `quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)` in the chapter:

- (A) each `nn.Linear` became `DynamicQuantizedLinear`
- (B) the weight dtype was `torch.qint8` with `per_tensor_affine` scheme and zero point 0
- (C) the state dict shrank from 275,677 to 72,717 bytes
- (D) the predicted classes changed for half of the samples
- (E) activations are quantized at run time for every call

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct (printed).
- (D) Wrong: argmax agreement was 1.0.
- (E) Correct: that is "dynamic".

</details>

**Q78 (multiple — select all that apply).** About `QuantStub` and `DeQuantStub` in eager-mode static quantization:

- (A) They mark where float tensors are converted to quantized tensors and back
- (B) After `convert`, the `QuantStub` becomes a `Quantize` module with a calibrated scale and zero point
- (C) After `convert`, the `DeQuantStub` becomes a `DeQuantize` module
- (D) They are required for dynamic quantization

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: e.g. `Quantize(scale=tensor([0.0610]), zero_point=tensor([62]), dtype=torch.quint8)`.
- (C) Correct.
- (D) Wrong: `quantize_dynamic` needs no stubs; it quantizes activations inside each dynamic module.

</details>

**Q79 (multiple — select all that apply).** What does fusing `conv`, `bn`, `relu` before static quantization accomplish?

- (A) BatchNorm is folded into the convolution's weights and bias
- (B) The three become one quantized kernel (`QuantizedConvReLU2d`)
- (C) `bn` and `relu` become `Identity`
- (D) The conv output zero point becomes 0 because ReLU outputs are non-negative
- (E) The model must be in training mode for this

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.** All visible in the printed converted model.

- (E) Wrong: PTQ fusion uses `eval()` mode (`fuse_modules_qat` is the QAT variant).

</details>

**Q80 (single).** What is the order of the static PTQ steps?

- (A) convert → calibrate → prepare → fuse
- (B) fuse → set qconfig → prepare (insert observers) → calibrate → convert
- (C) prepare → fuse → convert → calibrate
- (D) calibrate → fuse → convert

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A), (C), (D) Wrong orders: observers must exist before calibration, and conversion uses the recorded ranges.
- (B) Correct.

</details>

**Q81 (single).** `torch.fake_quantize_per_tensor_affine(x, 0.1, 0, -10, 10)` for `x = linspace(-2, 2, 9)`, then `.sum().backward()`. What is `x.grad`?

- (A) all ones
- (B) `[0, 0, 1, 1, 1, 1, 1, 0, 0]`
- (C) all zeros
- (D) `[1, 1, 0, 0, 0, 0, 0, 1, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The representable range is $[-1, 1]$; the STE passes gradient 1 inside (including the end points $\pm1$) and 0 for the clipped $\pm1.5, \pm2$.

- (A) Ignores clipping.
- (B) Correct.
- (C) Rounding's true derivative (zero) is exactly what the STE avoids.
- (D) Reversed.

</details>

**Q82 (multiple — select all that apply).** About quantization-aware training:

- (A) Fake quantization (quantize then dequantize in float) is inserted in the forward pass
- (B) The straight-through estimator treats rounding as the identity in the backward pass (inside the range)
- (C) It usually recovers accuracy lost by PTQ at low bit widths
- (D) It removes the need to call `convert` afterwards
- (E) In Exercise 26.10, 4-bit QAT roughly halved the 4-bit PTQ error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct.
- (D) Wrong: `convert` produces the real quantized modules.
- (E) Correct: RMSE 0.078 (PTQ) vs 0.037 (QAT).

</details>

**Q83 (single).** Where do PyTorch's newer quantization flows (PT2E, int4 weight-only for LLMs, float8 training) live?

- (A) `torch.jit.quantized`
- (B) The separate torchao library
- (C) `torch.onnx`
- (D) `torch.nn.utils.prune`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The eager `torch.ao.quantization` APIs are deprecated in its favour (and emit deprecation warnings).

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q84 (multiple — select all that apply).** Common reasons for a large accuracy drop after static PTQ:

- (A) calibration data not representative (wrong preprocessing, too few samples)
- (B) forgetting `model.eval()` before fusing and calibrating
- (C) activation outliers stretching ranges
- (D) quantizing sensitive first/last layers
- (E) using per-channel weight quantization

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: per-channel weights *reduce* error.

</details>

## Part K — Pruning, sparsity and distillation (Q85–Q91)

**Q85 (single).** After `prune.l1_unstructured(lin, "weight", amount=0.5)`, which are the parameters and buffers of `lin`?

- (A) parameters `['bias', 'weight']`, buffers `[]`
- (B) parameters `['bias', 'weight_orig']`, buffers `['weight_mask']`
- (C) parameters `['weight_mask']`, buffers `['weight_orig']`
- (D) parameters `['bias']`, buffers `['weight']`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A forward pre-hook recomputes `weight = weight_orig * weight_mask`.

- (A) That is after `prune.remove`.
- (B) Correct.
- (C), (D) Wrong roles.

</details>

**Q86 (multiple — select all that apply).** What does `prune.remove(lin, "weight")` do?

- (A) Makes the pruning permanent: `weight` becomes a normal parameter with zeros
- (B) Deletes `weight_orig`, `weight_mask` and the hook
- (C) Restores the pruned weights
- (D) Removes the mask multiplication from an exported graph
- (E) Shrinks the weight matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.** Exercise 26.11 counted 2 `aten.mul` nodes before and 0 after.

- (A), (B), (D) Correct.
- (C) Wrong: zeros stay.
- (E) Wrong: shape is unchanged; only structured pruning plus rebuilding shrinks it.

</details>

**Q87 (single).** Global magnitude pruning at 60% over two layers gave 51.5% and 77% sparsity. Why uneven?

- (A) A bug in PyTorch
- (B) One threshold is applied to all weights, and the layers' weight magnitudes differ (the second layer has larger fan-in, hence smaller initial weights)
- (C) The second layer has more weights
- (D) Biases were pruned too

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Intended behaviour.
- (B) Correct.
- (C) The second layer actually has fewer weights (100 vs 200).
- (D) Only weights were pruned.

</details>

**Q88 (multiple — select all that apply).** When does pruning give real speed-ups?

- (A) Structured pruning followed by building smaller dense layers
- (B) Very high sparsity with sparse kernels
- (C) Hardware-supported 2:4 semi-structured sparsity on recent GPUs
- (D) Any unstructured sparsity in a dense tensor
- (E) Exercise 26.12's shrunk 32-unit model ran faster on CPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C) Correct.
- (D) Wrong: dense kernels multiply zeros at full cost.
- (E) Correct.

</details>

**Q89 (single).** In Worked example 26.2, what recovered most of the accuracy lost at 90% sparsity?

- (A) Quantization
- (B) A few hundred fine-tuning steps with the mask fixed
- (C) Re-initialising the pruned weights
- (D) Nothing; accuracy stayed low

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Accuracy dropped from 0.915 (dense) to 0.782 right after pruning and climbed back to 0.880 after 300 fine-tuning steps.

- (A) Quantization changed accuracy by at most about one point.
- (B) Correct.
- (C) Would break the mask's purpose.
- (D) Contradicts the results.

</details>

**Q90 (single).** In the distillation loss $(1-\alpha)\mathrm{CE} + \alpha T^2 \mathrm{KL}(\mathrm{softmax}(z_t/T)\,\|\,\mathrm{softmax}(z_s/T))$, why the factor $T^2$?

- (A) To make the loss positive
- (B) Softened gradients scale as $1/T^2$; multiplying by $T^2$ keeps their magnitude comparable across temperatures
- (C) To normalise probabilities
- (D) It has no purpose

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) KL is already non-negative.
- (B) Correct.
- (C) Softmax already normalises.
- (D) Wrong.

</details>

**Q91 (multiple — select all that apply).** About knowledge distillation:

- (A) The student learns from the teacher's softened probabilities ("dark knowledge"), not only hard labels
- (B) Teacher and student logits must use the same temperature in the KL term
- (C) It requires the student to have the same architecture as the teacher
- (D) It is often combined with pruning and quantization to recover accuracy
- (E) `F.kl_div` expects log-probabilities for its first argument

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) Correct.
- (C) Wrong: the student is usually much smaller.

</details>

## Part L — Serving, edge and production (Q92–Q100)

**Q92 (multiple — select all that apply).** Inference-time basics for serving include:

- (A) `model.eval()`
- (B) `torch.inference_mode()` around the forward pass
- (C) warm-up requests at start-up
- (D) loading the model once at start-up, not per request
- (E) `optimizer.zero_grad()` before every request

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: there is no optimizer at inference time.

</details>

**Q93 (single).** A tensor `y` produced inside `torch.inference_mode()` has:

- (A) `requires_grad=True`, `is_inference()=False`
- (B) `requires_grad=False`, `is_inference()=True`
- (C) `requires_grad=False`, `is_inference()=False`
- (D) an error when created

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Inference tensors cannot later be used in autograd.

- (A), (C) Wrong flags.
- (B) Correct (printed).
- (D) No.

</details>

**Q94 (multiple — select all that apply).** Which are correct practices for measuring serving latency?

- (A) Report percentiles such as p50 and p99, not only the mean
- (B) Discard warm-up iterations
- (C) Measure with realistic batch sizes and concurrency
- (D) Report the mean of the first five calls
- (E) Measure on the target hardware

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: users experience the tail; in the chapter's runs p99 was several to a hundred times the median.
- (B) Correct: first calls include one-time initialisation.
- (C) Correct: batching effects only appear under concurrency.
- (D) Wrong: those are exactly the warm-up calls.
- (E) Correct.

</details>

**Q95 (multiple — select all that apply).** In the chapter's dynamic batcher:

- (A) requests wait at most `max_wait` for companions before a batch runs
- (B) `max_batch` bounds batch size and memory
- (C) each client receives its own row through a `Future`
- (D) results matched a single batched reference forward pass
- (E) the batch size can exceed the number of concurrent clients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) Correct.
- (E) Wrong: each client waits for its answer before sending the next request, so with 8 clients batches never exceed 8.

</details>

**Q96 (single).** For a 256→1024→256 MLP on one CPU thread, throughput (samples/s) at batch sizes 1, 8, 64:

- (A) is constant
- (B) grows with batch size, because weights are reused across samples and per-call overhead is amortised
- (C) decreases with batch size
- (D) is highest at batch 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 26.13 printed `throughput grows with batch size: True`.

- (A), (C), (D) Contradict the measurement and the memory-bound argument.

</details>

**Q97 (multiple — select all that apply).** Which belong in a minimal but responsible model server?

- (A) input validation (shape, dtype, size limits) with an error response
- (B) model loaded once at start-up
- (C) `inference_mode` around inference
- (D) unpickling uploaded model files sent by clients
- (E) per-worker thread settings to avoid oversubscription

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: the chapter's server returned HTTP 400 for a malformed input.
- (B), (C), (E) Correct.
- (D) Wrong: never unpickle untrusted files.

</details>

**Q98 (single).** What is a golden test in a deployment bundle?

- (A) A test that the model has 100% accuracy
- (B) Stored fixed inputs and expected outputs, re-run against the deployed artefact with a stated tolerance
- (C) A gold-standard dataset for training
- (D) A benchmark of the fastest GPU

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Worked example 26.3's `verify` failed after a tiny weight change (max error $3.7\times10^{-3}$).

- (A), (C), (D) No.
- (B) Correct.

</details>

**Q99 (multiple — select all that apply).** About ExecuTorch:

- (A) It is PyTorch's on-device runtime for mobile and embedded targets
- (B) Its pipeline is `torch.export` → `to_edge` → delegate partitions (e.g. XNNPACK) → `to_executorch` → `.pte`
- (C) It plans memory statically, so no allocator runs at inference time
- (D) It requires shipping the full PyTorch library to the phone
- (E) It replaces the deprecated TorchScript lite interpreter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A)–(C), (E) Correct.
- (D) Wrong: the runtime is small (hundreds of kilobytes).

</details>

**Q100 (single).** A parity harness compares a bf16 copy of a model against fp32 and reports relative error $4\times10^{-3}$ against a tolerance of $10^{-3}$. The right conclusion?

- (A) bf16 is broken
- (B) The error is consistent with bf16's 8-bit mantissa (unit roundoff $\approx 4\times10^{-3}$); the tolerance is unrealistic for bf16, and whether that error is acceptable must be decided on the task metric
- (C) Increase the batch size
- (D) The fp32 model is wrong

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Exercise 26.14's harness flagged exactly this case.

- (A) It behaves as expected for the format.
- (B) Correct.
- (C) Irrelevant.
- (D) The reference is fp32.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can ship, compress, serve and verify models confidently. |
| 75–89 | Strong: revisit the parts where you missed questions (often export shapes and quantization details). |
| 60–74 | Working knowledge: redo the worked examples and Exercises 26.4–26.10. |
| below 60 | Re-read Sections 26.2–26.8 and run every example yourself before moving on. |

Back to [Chapter 26](../chapters/26-deployment.md).
