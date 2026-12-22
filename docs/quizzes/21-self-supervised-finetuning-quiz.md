# Chapter 21 quiz — Self-supervised learning and fine-tuning

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions grouped by the concept sections of [Chapter 21](../chapters/21-self-supervised-finetuning.md). "Single" questions have exactly one correct option; "multiple" questions may have several correct options — select all of them. Decide before opening each explanation; every option is explained. Code outputs quoted here were checked with PyTorch 2.x on CPU.

## Part A — The SSL landscape and evaluation protocols (Q1–Q9)

**Q1 (single).** What distinguishes self-supervised learning from supervised learning?

- (A) It uses no loss function
- (B) The training signal is constructed from the data itself, without human labels
- (C) It only works for images
- (D) It requires reinforcement learning

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) SSL methods have losses (InfoNCE, reconstruction, next-token cross-entropy).
- (B) Correct: pretext tasks such as "match two views" or "fill in masked patches" generate targets from unlabeled data.
- (C) Language models are the most successful SSL example.
- (D) No reward or environment is involved.

</details>

**Q2 (multiple — select all that apply).** Which pairs of family and collapse-avoidance mechanism are correct?

- (A) Contrastive (SimCLR) — negatives
- (B) BYOL/SimSiam — predictor plus stop-gradient
- (C) Barlow Twins/VICReg — variance and decorrelation terms
- (D) MAE — negatives in the decoder
- (E) DINO — teacher centering and sharpening

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Correct: pushing other samples apart forbids a constant embedding.
- (B) Correct: removing either collapsed training in Section 21.5.
- (C) Correct: these losses are large for collapsed embeddings.
- (D) Wrong: MAE uses no negatives; the pixel-reconstruction target itself prevents collapse.
- (E) Correct (Exercise 21.8).

</details>

**Q3 (multiple — select all that apply).** Which evaluation protocols train parameters using the downstream labels?

- (A) Linear probe
- (B) $k$-NN classification in embedding space
- (C) Fine-tuning
- (D) Few-shot linear probe

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Correct: a linear classifier is trained on frozen features.
- (B) Wrong: $k$-NN only stores labelled embeddings and votes; nothing is trained, which makes it ideal for monitoring during pretraining.
- (C) Correct: everything is trained.
- (D) Correct: still trains a classifier, just on few labels.

</details>

**Q4 (single).** In Section 21.1 a randomly initialised CNN gave a linear-probe accuracy of 0.743 on shapes, while raw pixels gave 0.374. What is the right conclusion?

- (A) The random CNN is a trained model
- (B) Random convolutions plus pooling already provide useful (partly translation-invariant) features, so SSL must be compared against this baseline, not chance
- (C) Raw pixels are always better
- (D) Linear probes are broken

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No training happened.
- (B) Correct.
- (C) They were much worse here.
- (D) The probe works; the baseline is just strong.

</details>

**Q5 (multiple — select all that apply).** Good practice when linear-probing a frozen encoder:

- (A) put the encoder in `eval()` mode while extracting features
- (B) standardise features with training-set statistics only
- (C) use the same probe optimiser and steps for every method compared
- (D) fit the standardisation on the test set

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: BatchNorm and Dropout behave differently in training mode.
- (B) Correct.
- (C) Correct: probe hyper-parameters can change rankings.
- (D) Wrong: leaks test information.

</details>

**Q6 (single).** Which protocol best matches the purpose of SSL — learning from few labels?

- (A) Fine-tuning with all labels
- (B) A low-label probe (e.g. 10 labels per class)
- (C) Measuring the pretraining loss
- (D) Counting parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) With many labels supervised training may need no pretraining.
- (B) Correct: SimCLR raised 40-label accuracy from 0.511 to 0.945 in Section 21.4.
- (C) The loss is not comparable across methods.
- (D) Irrelevant to representation quality.

</details>

**Q7 (multiple — select all that apply).** Why can MAE look weak under a linear probe yet useful after fine-tuning (at scale)?

- (A) Its features are not linearly separable but are a good initialisation
- (B) Linear probes only measure linear accessibility of information
- (C) MAE does not learn anything
- (D) Fine-tuning can reorganise features with labels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct (He et al. 2022).
- (B) Correct.
- (C) Wrong: it reconstructs masked patches well (MSE 0.040 vs 0.0755 for zeros).
- (D) Correct.

</details>

**Q8 (single).** The `shapes` generator draws position, size and brightness at random. Which property must a good representation for shape classification have?

- (A) Sensitivity to position
- (B) Invariance to position, size and brightness, sensitivity to shape
- (C) Invariance to shape
- (D) Sensitivity to pixel noise

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Position is a nuisance here.
- (B) Correct.
- (C) Shape is the label.
- (D) Noise is a nuisance.

</details>

**Q9 (single).** Language models trained by next-token prediction are an example of

- (A) supervised learning with human labels
- (B) generative self-supervised learning
- (C) contrastive learning
- (D) reinforcement learning only

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The "labels" are the next tokens of the text itself.
- (B) Correct ([Chapter 16](../chapters/16-language-models.md)).
- (C) There are no positive/negative pairs.
- (D) RL fine-tuning may follow, but pretraining is self-supervised.

</details>

## Part B — Augmentations (Q10–Q18)

**Q10 (single).** In SimCLR-style methods, the augmentation family mainly determines

- (A) the batch size
- (B) which information the representation learns to ignore (its invariances)
- (C) the optimizer
- (D) the number of classes

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Independent.
- (B) Correct: views must map together, so whatever differs between views is discarded.
- (C) Independent.
- (D) SSL uses no classes.

</details>

**Q11 (single).** `F.affine_grid(theta, size)` with a translation of $+0.25$ in the $x$ entry, followed by `grid_sample`, moved a vertical bar from column 8 to column 6 of a 16-wide image. Why left?

- (A) A bug in PyTorch
- (B) `theta` maps *output* coordinates to *input* sampling locations: each output pixel reads from 0.25 units (2 pixels) to its right, so content shifts left
- (C) Because of `align_corners=False`
- (D) Because the image is flipped

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Documented behaviour.
- (B) Correct: think "where do I read from?". $0.25\times16/2=2$ pixels.
- (C) That only affects sub-pixel alignment.
- (D) No flip was applied.

</details>

**Q12 (multiple — select all that apply).** About `affine_grid`/`grid_sample`:

- (A) `align_corners` must be the same in both calls
- (B) the identity matrix reproduces the input (to round-off)
- (C) they are differentiable with respect to the input image
- (D) they only work with integer translations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: otherwise every warp is off by half a pixel.
- (B) Correct: error `6e-07` in the chapter.
- (C) Correct: bilinear interpolation is differentiable.
- (D) Wrong: arbitrary real-valued affine maps.

</details>

**Q13 (single).** A random resized crop of relative size $s$ centred at $(c_x,c_y)$ in normalised coordinates corresponds to

- (A) $\theta=\begin{bmatrix}s&0&c_x\\0&s&c_y\end{bmatrix}$ with $|c|\le1-s$
- (B) $\theta=\begin{bmatrix}1/s&0&0\\0&1/s&0\end{bmatrix}$
- (C) $\theta=\begin{bmatrix}s&c_x&0\\c_y&s&0\end{bmatrix}$
- (D) $\theta=\begin{bmatrix}1&0&s\\0&1&s\end{bmatrix}$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct (Exercise 21.3): reading from a window of half-width $s$ around $c$ zooms in.
- (B) That zooms *out* (reads outside the image).
- (C) Puts translations in the shear entries.
- (D) A pure translation by $s$.

</details>

**Q14 (multiple — select all that apply).** Which augmentations would be harmful for a digit classifier?

- (A) Rotations by 180°
- (B) Small translations
- (C) Horizontal flips
- (D) Mild Gaussian noise

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Harmful: 6 becomes 9.
- (B) Fine.
- (C) Harmful: flipped 2, 3, 7 are not digits of the same class (and some become others).
- (D) Fine.

</details>

**Q15 (single).** Section 21.2 found the pixel distance between two augmented views of the same image (5.504) nearly equal to that between views of different images (5.754). What does this show?

- (A) The augmentation is broken
- (B) Pixel space is useless for recognising shape under these nuisances, so an encoder must learn to map views together
- (C) The images are identical
- (D) The noise is too small

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is working as intended.
- (B) Correct.
- (C) They differ.
- (D) Noise is only one of several nuisances.

</details>

**Q16 (single).** How many pixels does a $5\times5$ cutout zero when centred well inside a $16\times16$ image?

- (A) 5
- (B) 16
- (C) 25
- (D) 36

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) That is one side.
- (B) No.
- (C) Correct: $|dy|\le2$ and $|dx|\le2$ gives $5\times5$.
- (D) That would be $6\times6$.

</details>

**Q17 (multiple — select all that apply).** Why prefer batched augmentation tensors over per-sample Python loops?

- (A) One vectorised call replaces thousands of small ones
- (B) It runs on the GPU together with the model
- (C) Per-sample randomness becomes impossible
- (D) It is differentiable, enabling differentiable augmentation

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: per-sample parameters are drawn as tensors (one scale, angle, shift per sample).
- (D) Correct.

</details>

**Q18 (single).** SimCLR's ablations found that the colour-distortion augmentation is important because

- (A) it adds more data
- (B) without it the network can match views by colour histograms, a shortcut that ignores shape
- (C) it speeds up training
- (D) colour is the label

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It creates no new images beyond views.
- (B) Correct: crops of one image share a colour histogram.
- (C) It does not.
- (D) There are no labels.

</details>

## Part C — InfoNCE and NT-Xent (Q19–Q30)

**Q19 (single).** For a batch of $N$ images, how many negatives does each anchor have in NT-Xent?

- (A) $N-1$
- (B) $2N-2$
- (C) $2N-1$
- (D) $N$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Ignores the second views of other images.
- (B) Correct: $2N$ embeddings minus itself minus its partner.
- (C) That counts the partner as well (the softmax has $2N-1$ candidates).
- (D) No.

</details>

**Q20 (single).** For $N=3$, the NT-Xent target vector is

- (A) `[0, 1, 2, 3, 4, 5]`
- (B) `[3, 4, 5, 0, 1, 2]`
- (C) `[1, 0, 3, 2, 5, 4]`
- (D) `[0, 0, 0, 0, 0, 0]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Asks every row to pick itself (masked): infinite loss.
- (B) Correct: rows $0..2$ partner with $3..5$ and vice versa.
- (C) Pairs neighbouring rows, which are different images.
- (D) That is the MoCo convention where the positive is column 0.

</details>

**Q21 (multiple — select all that apply).** Why is the diagonal of the similarity matrix filled with $-\infty$?

- (A) Self-similarity is always maximal (1 after normalisation) and must not count as a candidate
- (B) $e^{-\infty}=0$ removes it from the softmax denominator
- (C) Filling with 0 would still add $e^0=1$ to the denominator
- (D) It makes the loss non-negative

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Cross-entropy is non-negative anyway.

</details>

**Q22 (single).** With $N=256$, what is the random-guess level of the NT-Xent loss?

- (A) $\log 256\approx5.55$
- (B) $\log 511\approx6.24$
- (C) $\log 2\approx0.69$
- (D) $0$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is $\log N$.
- (B) Correct: uniform over $2N-1=511$ candidates; the chapter printed `6.2364`.
- (C) No.
- (D) That is a perfect model.

</details>

**Q23 (multiple — select all that apply).** About the InfoNCE bound $I(\mathbf{x};\mathbf{x}^+)\ge\log K-\mathcal{L}$:

- (A) the bound can never exceed $\log K$
- (B) more negatives (larger $K$) allow a tighter bound on large mutual information
- (C) it motivates large batches or memory queues (MoCo)
- (D) minimising the loss minimises mutual information

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: $\mathcal{L}\ge0$.
- (B) Correct.
- (C) Correct.
- (D) Wrong: it maximises a lower bound.

</details>

**Q24 (single).** The gradient of $\ell_i$ with respect to a negative similarity $s_{ik}$ is

- (A) $-1/\tau$
- (B) $p_{ik}/\tau$
- (C) $0$
- (D) $(1-p_{ik})/\tau$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the positive's term (minus its softmax weight).
- (B) Correct (Exercise 21.5): proportional to the negative's softmax weight.
- (C) Negatives are pushed.
- (D) Wrong form.

</details>

**Q25 (single).** With negative similarities $[0.9,0.5,0.2,0.0]$ and $\tau=0.05$, the softmax weights over negatives are approximately

- (A) uniform
- (B) `[1, 0, 0, 0]`: all gradient goes to the hardest negative
- (C) `[0.39, 0.26, 0.19, 0.16]`
- (D) `[0, 0, 0, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the large-$\tau$ limit.
- (B) Correct (printed `[1. 0. 0. 0.]`).
- (C) That is $\tau=1$.
- (D) Reversed.

</details>

**Q26 (multiple — select all that apply).** About alignment and uniformity (Wang & Isola):

- (A) alignment measures how close positive pairs are
- (B) uniformity measures how spread out normalised embeddings are on the sphere
- (C) collapsed embeddings have perfect alignment but the worst uniformity
- (D) alignment alone is a good training objective

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct: `[0.0, -0.0]` in the chapter.
- (D) Wrong: it is minimised by collapse.

</details>

**Q27 (single).** Why must embeddings be normalised before the dot product in NT-Xent?

- (A) To save memory
- (B) Otherwise similarities are unbounded, the temperature loses meaning and training can diverge by growing norms
- (C) To make the matrix symmetric
- (D) `cross_entropy` requires unit vectors

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct.
- (C) $ZZ^\top$ is symmetric anyway.
- (D) It accepts any logits.

</details>

**Q28 (single).** Identical views pointing in random directions gave an NT-Xent of only 0.034 at $\tau=0.1$ with $N=256$, $d=128$. Why so low?

- (A) A bug
- (B) Each partner has similarity 1, while random directions in 128-D have similarities near 0, so the softmax concentrates on the partner
- (C) The temperature was too high
- (D) The batch was too small

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It is the expected behaviour.
- (B) Correct: $e^{10}$ vs a sum of about $510\,e^{0\pm0.9}$.
- (C) A higher $\tau$ would raise the loss.
- (D) Not the reason.

</details>

**Q29 (multiple — select all that apply).** In multi-GPU contrastive training:

- (A) negatives should be gathered from all processes
- (B) the gather must preserve gradients for the local part
- (C) otherwise the effective number of negatives is only the per-device batch
- (D) it does not matter

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct ([Chapter 24](../chapters/24-distributed-training.md)).
- (C) Correct.
- (D) Wrong.

</details>

**Q30 (single).** `F.cross_entropy(sim, target)` where `sim` is the $(2N,2N)$ masked similarity matrix divided by $\tau$ computes

- (A) a regression loss
- (B) the average over all $2N$ anchors of a $(2N-1)$-way classification loss
- (C) only the loss for the first $N$ anchors
- (D) a KL divergence between views

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct: the symmetric NT-Xent.
- (C) All rows are included.
- (D) No.

</details>

## Part D — SimCLR in practice (Q31–Q38)

**Q31 (single).** After SimCLR pretraining, which network is evaluated and transferred?

- (A) The projection head output $g(f(\mathbf{x}))$
- (B) The encoder output $f(\mathbf{x})$, with the head discarded
- (C) The augmentation pipeline
- (D) The similarity matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) The head discards augmentation-related information; probes are worse after it.
- (B) Correct.
- (C) Not a network.
- (D) Not a representation.

</details>

**Q32 (multiple — select all that apply).** In Section 21.4, SimCLR pretraining for 600 steps:

- (A) raised the 1,000-label probe from 0.751 to 0.987
- (B) raised the 40-label probe from 0.511 to 0.945
- (C) raised $k$-NN accuracy from 0.633 to 0.984
- (D) used the shape labels during pretraining

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: `x, _ = shapes(128)` discards the labels.

</details>

**Q33 (single).** The NT-Xent loss fell from 5.541 to 3.919. Why is 5.541 the starting reference?

- (A) It is $\log(2N-1)$ for $N=128$, the random-guess level
- (B) It is the supervised loss
- (C) It is $\log 4$ for four classes
- (D) It is arbitrary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: $\log255=5.541$.
- (B) No labels.
- (C) $\log4=1.386$.
- (D) It is the uniform-softmax value.

</details>

**Q34 (multiple — select all that apply).** Why does the SimCLR projection head help?

- (A) It lets the contrastive loss discard information (e.g. augmentation parameters) in the head rather than in the encoder
- (B) It increases the batch size
- (C) Features before a non-linear head retain more general information
- (D) It is required for the loss to be defined

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Correct.
- (B) No.
- (C) Correct: SimCLR found 10+ points better probes before the head.
- (D) The loss could be applied to $f$ directly, just with worse results.

</details>

**Q35 (single).** You double the batch size from 128 to 256 and the NT-Xent loss rises. Is training worse?

- (A) Yes, always
- (B) Not necessarily: the random-guess level rises from $\log255$ to $\log511$; compare probes, not losses
- (C) The loss cannot rise
- (D) Yes, because negatives hurt

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Losses at different batch sizes are on different scales.
- (B) Correct.
- (C) It can.
- (D) More negatives usually help.

</details>

**Q36 (multiple — select all that apply).** `features()` in the chapter sets `enc.eval()` before extracting features and `enc.train()` afterwards. Why restore training mode?

- (A) To re-enable gradient computation
- (B) So that BatchNorm layers go back to using batch statistics when pretraining continues
- (C) So that Dropout (if present) is active again during pretraining
- (D) It is unnecessary

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B, C.**

- (A) Wrong: the module mode does not control autograd; `torch.no_grad()` does.
- (B) Correct: an evaluation in the middle of training must not leave layers in inference behaviour.
- (C) Correct, for the same reason.
- (D) Wrong: forgetting it silently changes training for mode-dependent layers.

</details>

**Q37 (multiple — select all that apply).** Signs that a contrastive pretraining run uses a shortcut:

- (A) the pretext loss drops very fast but probe accuracy stays low
- (B) views can be matched by low-level statistics (brightness, noise pattern, colour histogram)
- (C) $k$-NN accuracy rises steadily
- (D) adding stronger photometric augmentation raises probe accuracy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) That is healthy.
- (D) Correct: closing a shortcut forces semantic features.

</details>

**Q38 (single).** The $k$-NN evaluation in the chapter uses `(f_te @ f_tr.T).topk(k)` on normalised features. This ranks neighbours by

- (A) Euclidean distance of raw features
- (B) cosine similarity
- (C) random order
- (D) label agreement

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Features were normalised, so dot products are cosines (equivalent to Euclidean ranking on the sphere, but not on raw features).
- (B) Correct.
- (C) No.
- (D) Labels are only used for voting.

</details>

## Part E — Non-contrastive methods and collapse (Q39–Q50)

**Q39 (single).** Without negatives, the trivial minimiser of $\|\mathbf{z}_1-\mathbf{z}_2\|^2$ is

- (A) the identity map
- (B) a constant embedding for every input (complete collapse)
- (C) a random projection
- (D) the supervised solution

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Different views have different pixels.
- (B) Correct.
- (C) Random projections of different views differ.
- (D) No labels.

</details>

**Q40 (multiple — select all that apply).** BYOL's components:

- (A) online network with a predictor
- (B) target network updated as an EMA of the online weights
- (C) no gradient through the target branch
- (D) explicit negatives from a queue

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: that is MoCo.

</details>

**Q41 (single).** In Section 21.5, which SimSiam variant did *not* collapse?

- (A) Without stop-gradient
- (B) Without predictor
- (C) With both stop-gradient and predictor
- (D) All collapsed

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) std `0.0090`.
- (B) std `0.0079`.
- (C) Correct: std `0.2363`, close to $1/\sqrt{16}=0.25$.
- (D) The full method did not.

</details>

**Q42 (multiple — select all that apply).** Which statements about the collapsed SimSiam runs are true?

- (A) They reached a *lower* loss (about $-0.9996$) than the healthy run ($-0.911$)
- (B) Their $k$-NN accuracy dropped to near 0.5
- (C) A low loss is a warning sign for non-contrastive methods
- (D) Their embeddings were uniformly spread on the sphere

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct (`0.502`, `0.527` vs `0.662`).
- (C) Correct.
- (D) Wrong: all point in nearly the same direction.

</details>

**Q43 (single).** For $d$-dimensional normalised embeddings, a healthy per-dimension standard deviation is about

- (A) 1
- (B) $1/\sqrt d$
- (C) 0
- (D) $d$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Unit vectors cannot have unit variance in every coordinate.
- (B) Correct: the squared coordinates of a random unit vector average $1/d$.
- (C) Collapse.
- (D) Impossible.

</details>

**Q44 (single).** The Barlow Twins loss pushes the cross-correlation matrix of the two views' standardised embeddings towards

- (A) zero
- (B) the identity
- (C) all ones
- (D) a random matrix

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Zero diagonal would mean the views are unrelated.
- (B) Correct: diagonal 1 (invariance), off-diagonal 0 (no redundancy).
- (C) Would mean perfectly redundant dimensions.
- (D) No.

</details>

**Q45 (multiple — select all that apply).** VICReg's three terms:

- (A) variance: hinge keeping each dimension's standard deviation above a threshold
- (B) invariance: MSE between views
- (C) covariance: penalise off-diagonal covariance
- (D) contrastive: push apart negatives

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: VICReg uses no negatives.

</details>

**Q46 (single).** In the chapter's loss check, which loss *failed* to distinguish collapsed from good embeddings?

- (A) Barlow Twins
- (B) VICReg
- (C) The pure invariance MSE
- (D) None

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) It gave `31.678` for complete collapse vs `0.012` for good.
- (B) It gave `49.299` and `260.490` vs `0.884`.
- (C) Correct: the MSE was *smallest* for collapsed cases.
- (D) The invariance term failed.

</details>

**Q47 (multiple — select all that apply).** Correct BYOL/MoCo target-network handling:

- (A) update the target after `optimizer.step()`
- (B) do the EMA under `torch.no_grad()`
- (C) never pass target parameters to the optimizer
- (D) backpropagate through the target to speed up learning

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: that removes the stop-gradient and can collapse.

</details>

**Q48 (single).** If the online weights stay fixed, after $k$ EMA steps with decay $\beta$ the target-to-online gap is multiplied by

- (A) $k\beta$
- (B) $\beta^k$
- (C) $1-\beta^k$
- (D) $(1-\beta)^k$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct (Exercise 21.7).
- (C) That is the fraction of the gap already closed.
- (D) Far too fast.

</details>

**Q49 (single).** What does `xi.lerp_(theta, 1 - beta)` compute?

- (A) `xi = beta * theta + (1 - beta) * xi`
- (B) `xi = beta * xi + (1 - beta) * theta`
- (C) `xi = theta`
- (D) `xi = xi - beta * theta`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Reversed weights.
- (B) Correct: `lerp_(end, w)` gives `xi + w * (end - xi)`.
- (C) Only for $w=1$.
- (D) No.

</details>

**Q50 (multiple — select all that apply).** Dimensional collapse:

- (A) means embeddings vary only in a low-dimensional subspace
- (B) can leave the per-dimension standard deviation of normalised embeddings looking healthy
- (C) is exposed by the singular-value spectrum or effective rank
- (D) is impossible with contrastive losses

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct (Worked example 21.1).
- (C) Correct.
- (D) Wrong: Jing et al. (2022) documented it in contrastive learning.

</details>

## Part F — Masked modelling (Q51–Q59)

**Q51 (single).** What does this `patchify` produce for an input of shape `(3, 1, 16, 16)` with patch size 4?

```python
# no-check
t = x.unfold(2, 4, 4).unfold(3, 4, 4)
P = t.permute(0, 2, 3, 1, 4, 5).reshape(3, 16, 16)
```

- (A) `(3, 4, 4)`
- (B) `(3, 16, 16)`: 16 patches of 16 pixels
- (C) `(3, 1, 16, 16)`
- (D) `(3, 64, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is the patch grid only.
- (B) Correct: a $4\times4$ grid of patches, each flattened to 16 values.
- (C) That is the input.
- (D) Wrong grouping.

</details>

**Q52 (multiple — select all that apply).** The masking line `keep = torch.rand(n, L).argsort(1)[:, :k]`

- (A) selects a uniformly random subset of $k$ distinct patches per image
- (B) is fully vectorised across the batch
- (C) can select the same patch twice
- (D) is followed by `torch.gather` to pick the visible tokens

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct: the order of i.i.d. uniforms is a random permutation.
- (B) Correct.
- (C) Wrong: a permutation has no repeats.
- (D) Correct.

</details>

**Q53 (single).** Why does MAE use a high masking ratio (75%)?

- (A) To save GPU memory only
- (B) Images are spatially redundant; with low ratios masked patches are easy to interpolate, so the task teaches little — and encoding only 25% of tokens is cheap
- (C) Because BERT uses 75%
- (D) To make the loss larger

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Efficiency is a benefit, not the only reason.
- (B) Correct.
- (C) BERT masks 15% of tokens.
- (D) Not a goal.

</details>

**Q54 (multiple — select all that apply).** MAE implementation details:

- (A) the encoder processes only visible patches
- (B) masked positions in the decoder input get a shared learned mask token
- (C) the loss is computed on masked patches only
- (D) position embeddings are optional

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct, placed with `scatter`.
- (C) Correct.
- (D) Wrong: without them the model cannot know where visible patches came from.

</details>

**Q55 (single).** In Section 21.6, after MAE pretraining, fine-tuning with 200 labels gave 0.722 from MAE vs 0.752 from scratch. What is the most reasonable reading?

- (A) MAE is useless in general
- (B) At this tiny scale (16 tokens, two layers, 600 steps) MAE pretraining did not produce shape-relevant features; its benefits appear with large models and long pretraining
- (C) The MAE code is wrong, since its loss did not decrease
- (D) Fine-tuning always hurts

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Overgeneralises a small experiment.
- (B) Correct.
- (C) The loss fell from 0.0755 (zeros) to 0.0400.
- (D) No.

</details>

**Q56 (single).** Exercise 21.11 found that predicting the mean visible intensity gave masked-patch MSE 0.0799 vs 0.0793 for zeros. What does that imply about the MAE's 0.040?

- (A) Nothing
- (B) The MAE's reduction is genuinely learned spatial structure, not available from global intensity statistics
- (C) The MAE overfits
- (D) Zeros are the optimal predictor

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) It rules out a trivial explanation.
- (B) Correct.
- (C) It was evaluated on fresh samples during training.
- (D) The MAE does much better.

</details>

**Q57 (multiple — select all that apply).** Testing a patchify/unpatchify pair before training:

- (A) check that `unpatchify(patchify(x))` equals `x` exactly
- (B) a wrong permutation still lets training run, learning scrambled images
- (C) visualise a reconstruction of an unmasked image
- (D) unnecessary if the loss decreases

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: the chapter printed `True`.
- (B) Correct: why the test matters.
- (C) Correct.
- (D) Wrong: the loss decreases for a scrambled but consistent layout too.

</details>

**Q58 (single).** BERT's masked-language-model objective uses

- (A) MSE on pixels
- (B) cross-entropy over the vocabulary at masked token positions
- (C) contrastive loss between sentences
- (D) reconstruction of the whole sentence

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is MAE.
- (B) Correct.
- (C) Not the MLM objective.
- (D) Only masked positions contribute.

</details>

**Q59 (single).** `torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)` was used with `norm_first=True` layers. Why pass `enable_nested_tensor=False`?

- (A) It is required for correctness
- (B) The nested-tensor fast path is not used with `norm_first=True`; disabling it avoids a warning
- (C) It enables the GPU
- (D) It freezes the encoder

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Results are the same either way.
- (B) Correct: PyTorch otherwise warns that the option cannot be honoured.
- (C) Unrelated.
- (D) Unrelated.

</details>

## Part G — Transfer strategies and freezing (Q60–Q70)

**Q60 (multiple — select all that apply).** Correctly freezing a backbone requires

- (A) `p.requires_grad_(False)` for its parameters
- (B) passing only trainable parameters to the optimizer
- (C) putting its BatchNorm layers in `eval()` mode
- (D) deleting the backbone's buffers

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: robust against momentum/weight decay moving parameters with stale state.
- (C) Correct: running statistics are buffers and update in `train()` mode.
- (D) Wrong: buffers such as running means are needed.

</details>

**Q61 (single).** In Section 21.7, after `requires_grad_(False)` on the backbone, a forward pass in `train()` mode on shifted data changed the BatchNorm running mean. Why?

- (A) A bug
- (B) Running statistics are buffers updated during the forward pass in training mode, independent of `requires_grad`
- (C) The optimizer updated them
- (D) Because of weight decay

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Documented behaviour.
- (B) Correct.
- (C) No step was taken.
- (D) Unrelated.

</details>

**Q62 (single).** With a frozen backbone, five AdamW steps with weight decay left the frozen weight unchanged and `.grad` was `None`. Which design ensured this?

- (A) Calling `model.eval()`
- (B) Building the optimizer from `[p for p in model.parameters() if p.requires_grad]`
- (C) Setting the learning rate to zero
- (D) Using SGD

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Mode does not affect the optimizer.
- (B) Correct.
- (C) The LR was 1e-2.
- (D) AdamW was used.

</details>

**Q63 (single).** In a parameter-group optimizer, a group specifies `"weight_decay": 0.0` while the constructor passes `weight_decay=0.01`. Which value applies to that group?

- (A) 0.01
- (B) 0.0: group-level settings override defaults
- (C) the average
- (D) an error is raised

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Defaults apply only to groups that do not set the key.
- (B) Correct: the chapter printed `[0.01, 0.01, 0.0]`.
- (C) No.
- (D) It is allowed.

</details>

**Q64 (multiple — select all that apply).** LP-FT (linear probe, then fine-tune):

- (A) first trains only the head
- (B) then fine-tunes everything with a small learning rate
- (C) avoids distorting good features with gradients from a random head
- (D) won in the chapter's 40-label experiment

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct (Kumar et al. 2022).
- (D) Wrong: full fine-tuning won (0.682 vs 0.644) in that setting.

</details>

**Q65 (single).** In the 40-label experiment of Section 21.7, why did the linear probe (0.599) lose to training from scratch (0.661)?

- (A) The probe was buggy
- (B) Task B needed latent directions that the task-A classifier did not keep linearly accessible in its features
- (C) Linear probes always lose
- (D) Scratch training used more labels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No evidence of a bug.
- (B) Correct.
- (C) On shapes after SimCLR the probe was excellent.
- (D) Same 40 labels.

</details>

**Q66 (multiple — select all that apply).** Discriminative learning rates:

- (A) use smaller learning rates for earlier, more general layers
- (B) are implemented with optimizer parameter groups
- (C) require separate optimizers per layer
- (D) were popularised by ULMFiT

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: one optimizer with groups suffices.
- (D) Correct (Howard & Ruder 2018).

</details>

**Q67 (single).** Why report accuracy over several random draws of a small label set?

- (A) Required by PyTorch
- (B) With 40 labels the choice of examples moves accuracy by several points and can reverse rankings
- (C) To use more labels
- (D) To reduce training time

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct: scratch ranged 0.632–0.686 across draws.
- (C) Each draw has 40 labels.
- (D) It increases training time.

</details>

**Q68 (single).** Catastrophic forgetting during fine-tuning is mostly caused by

- (A) small learning rates
- (B) large early updates with a randomly initialised head, before the head has learned anything
- (C) frozen BatchNorm
- (D) using LoRA

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Small LRs reduce forgetting.
- (B) Correct: gradients through a random head distort features.
- (C) Frozen BN protects statistics.
- (D) LoRA is removable.

</details>

**Q69 (multiple — select all that apply).** In Worked example 21.3:

- (A) full fine-tuning dropped task-A accuracy (old head) from 0.927 to 0.567
- (B) with LoRA active, task A also degraded (0.494)
- (C) switching the LoRA adapter off restored task A exactly (0.927)
- (D) LoRA changed the base weights

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: adapted features do not suit the old head.
- (C) Correct.
- (D) Wrong: the base stays frozen; that is why disabling restores it.

</details>

**Q70 (single).** Freezing a model by wrapping its forward in `torch.no_grad()` instead of `requires_grad_(False)`

- (A) is identical in every respect
- (B) saves compute but hides intent and prevents later partial fine-tuning without code changes
- (C) trains the frozen weights
- (D) raises an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not identical: the flags remain `True`, and optimizers may still hold those parameters.
- (B) Correct.
- (C) Not by gradients, though weight decay on parameters in the optimizer could move them.
- (D) No error.

</details>

## Part H — LoRA (Q71–Q84)

**Q71 (single).** LoRA parametrises a weight update as

- (A) $\Delta W=\frac{\alpha}{r}BA$ with $B\in\mathbb{R}^{d_{\text{out}}\times r}$, $A\in\mathbb{R}^{r\times d_{\text{in}}}$
- (B) $\Delta W=\alpha W_0$
- (C) $\Delta W=\mathrm{diag}(\mathbf{v})$
- (D) $\Delta W=A+B$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct.
- (B) A rescaling, not LoRA.
- (C) Closer to (IA)³.
- (D) No low-rank structure.

</details>

**Q72 (single).** How many LoRA parameters does one $4096\times4096$ matrix need at $r=8$?

- (A) 32,768
- (B) 65,536
- (C) 16,777,216
- (D) 8

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Counts only one factor.
- (B) Correct: $8\cdot(4096+4096)$.
- (C) That is the full matrix.
- (D) No.

</details>

**Q73 (multiple — select all that apply).** LoRA initialisation:

- (A) $B=0$ so that $\Delta W=0$ and the model starts exactly at the pretrained one
- (B) $A$ random
- (C) both zero
- (D) with both zero, neither factor would receive a gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong.
- (D) Correct: $\partial L/\partial A=sB^\top G=0$ and $\partial L/\partial B=sGA^\top=0$.

</details>

**Q74 (single).** At initialisation ($B=0$), which factor receives a non-zero gradient?

- (A) $A$ only
- (B) $B$ only, equal to $s\,GA^\top$
- (C) both
- (D) neither

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) $\partial L/\partial A=sB^\top G=0$.
- (B) Correct (Exercise 21.12).
- (C) Only $B$.
- (D) $B$ does.

</details>

**Q75 (multiple — select all that apply).** In Section 21.8 the injected model had 3,328 trainable of 88,330 parameters. Which statements are right?

- (A) $3328=4(64+256)+4(256+256)$
- (B) the output was unchanged at initialisation
- (C) merging then gave the same outputs as the unmerged adapted model
- (D) the learned update had rank 64

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: rank 4, at most $r$.

</details>

**Q76 (single).** Why compute `(x @ A.T) @ B.T` rather than `x @ (B @ A).T` during training?

- (A) It is the only legal order
- (B) It never forms the $d_{\text{out}}\times d_{\text{in}}$ matrix and costs $O(r(d_{\text{in}}+d_{\text{out}}))$ per token
- (C) It changes the result
- (D) It is needed for merging

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Both are legal.
- (B) Correct.
- (C) Mathematically identical.
- (D) Merging forms $BA$ once.

</details>

**Q77 (multiple — select all that apply).** Benefits of merging LoRA into the base weights:

- (A) zero extra inference latency
- (B) a plain `nn.Linear` for deployment tools
- (C) the merge can be undone by subtracting the same update (in exact arithmetic)
- (D) merging in bf16 is always exact

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: Exercise 21.13 found 77.9% of weights unchanged by a bf16 merge.

</details>

**Q78 (single).** Exercise 21.13 merged a small update into bf16 weights. Why were most weights unchanged?

- (A) A bug in PyTorch
- (B) bf16 has an 8-bit significand, so updates much smaller than about $2^{-8}$ of a weight's magnitude round away
- (C) bf16 cannot represent negative numbers
- (D) The update was zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct.
- (C) It can.
- (D) The float32 merge changed every weight.

</details>

**Q79 (single).** The adapter-only checkpoint in Section 21.8 is built with

- (A) `torch.save(model)`
- (B) `{k: v for k, v in model.state_dict().items() if "lora_" in k}`
- (C) `model.parameters()`
- (D) `model.buffers()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Saves everything (and pickles code).
- (B) Correct: four tensors with 3,328 numbers.
- (C) Not a state dict and includes frozen weights.
- (D) Buffers are not adapters.

</details>

**Q80 (multiple — select all that apply).** LoRA via `torch.nn.utils.parametrize.register_parametrization`:

- (A) works for any weight tensor, including convolutions
- (B) stores the original weight under `parametrizations.weight.original`
- (C) adds the parametrization's own parameters (e.g. `A`, `B`) to the module
- (D) requires writing a new layer class for each layer type

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct: `(B @ A).view_as(W)`.
- (B) Correct.
- (C) Correct: `parametrizations.weight.0.A` and `.B`.
- (D) Wrong: that is the advantage.

</details>

**Q81 (single).** For random factors of fixed entry size, $\|BA\|_F$ grows like $\sqrt r$. With LoRA's $\alpha/r$ scaling, the update norm therefore

- (A) is constant in $r$
- (B) shrinks like $1/\sqrt r$
- (C) grows like $r$
- (D) grows like $\sqrt r$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is rsLoRA's $\alpha/\sqrt r$.
- (B) Correct: 1.31, 0.65, 0.32, 0.16 for $r=1,4,16,64$ in Exercise 21.9.
- (C) No.
- (D) That is unscaled.

</details>

**Q82 (multiple — select all that apply).** Why does low-rank adaptation work for large pretrained models?

- (A) fine-tuning updates have low intrinsic dimension
- (B) the pretrained features already contain most of what the task needs
- (C) large matrices are always low rank
- (D) the gradients of LoRA factors are projections of the full gradient

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct (Aghajanyan et al. 2021).
- (B) Correct.
- (C) Wrong: pretrained weights are typically full rank; the *update* is low rank.
- (D) Correct (Exercise 21.12), which explains how LoRA follows the full-fine-tuning signal within a subspace.

</details>

**Q83 (single).** In Worked example 21.2 a mixed batch used per-sample adapter indices. How were per-sample factors obtained?

- (A) A Python loop over samples
- (B) Stacking each adapter's $A$ (and $B$) into one tensor and indexing it with the adapter ids, then `einsum`
- (C) Merging both adapters into the base
- (D) Averaging the adapters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not vectorised.
- (B) Correct: the output matched per-adapter results exactly.
- (C) Would apply both to every sample.
- (D) Would mix tasks.

</details>

**Q84 (multiple — select all that apply).** Common LoRA training settings:

- (A) a higher learning rate than full fine-tuning
- (B) adapting all linear layers often beats a higher rank on only a few
- (C) base weights' `requires_grad` set to `False` before building the optimizer
- (D) $B$ initialised randomly and $A$ to zero is equivalent and standard

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: the standard is $A$ random, $B=0$ (the mirrored choice also starts at $\Delta W=0$ but is not the convention, and the scaling analysis differs).

</details>

## Part I — The PEFT zoo (Q85–Q93)

**Q85 (single).** BitFit trains

- (A) all weights
- (B) only bias vectors (plus the new head)
- (C) only LayerNorm scales
- (D) only the embeddings

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) That is full fine-tuning.
- (B) Correct.
- (C) A different variant.
- (D) No.

</details>

**Q86 (multiple — select all that apply).** Correct initialisations so that the model starts at the pretrained function:

- (A) adapter up-projection set to zero
- (B) (IA)³ scales set to one
- (C) LoRA $B$ set to zero
- (D) prompt vectors set to zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Wrong: prompts add new tokens to the input, so the function changes whatever their values; they are initialised small and random (or from real token embeddings).

</details>

**Q87 (single).** In the PEFT comparison of Section 21.9, which method came closest to full fine-tuning (0.668) with about a tenth of its trainable parameters?

- (A) Linear probe (0.597)
- (B) BitFit (0.604)
- (C) LoRA r=4 (0.643, 2,757 parameters)
- (D) (IA)³ (0.601)

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Far behind.
- (B) Barely above the probe.
- (C) Correct (adapters reached 0.634 with 5,789).
- (D) Barely above the probe.

</details>

**Q88 (multiple — select all that apply).** Why did BitFit and (IA)³ barely beat the linear probe on that task?

- (A) They can only shift or rescale existing features
- (B) The task needed new directions in feature space
- (C) They train too many parameters
- (D) Low-rank or bottleneck paths (LoRA, adapters) can create new feature combinations

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct.
- (C) Wrong: they train the fewest.
- (D) Correct.

</details>

**Q89 (single).** The QLoRA-style variant fake-quantized the frozen base to 4 bits per output channel. Its accuracy (0.642) vs plain LoRA (0.643) shows that

- (A) quantization always destroys models
- (B) here the low-rank update compensates for the quantization error, the premise of QLoRA
- (C) 4-bit weights are exact
- (D) LoRA was not trained

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Not here.
- (B) Correct.
- (C) They are rounded to 16 levels.
- (D) It was trained the same way.

</details>

**Q90 (single).** Symmetric per-output-channel int4 fake quantization in the chapter computes

- (A) `round(w / step).clamp(-8, 7) * step` with `step = max|w_row| / 7`
- (B) `w.half()`
- (C) `w.sign()`
- (D) `w / 16`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Correct: 16 integer levels per row, stored back as floats.
- (B) That is fp16, not int4.
- (C) 1-bit.
- (D) Scaling, not quantization.

</details>

**Q91 (multiple — select all that apply).** Prompt tuning with a frozen transformer encoder:

- (A) prepends trainable vectors to the token embeddings
- (B) trains only the prompts (and a head)
- (C) the gradient reaches the prompts through the frozen attention layers
- (D) the encoder's weights receive gradients

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Correct.
- (B) Correct: 128 prompt numbers plus 99 head parameters in the chapter.
- (C) Correct.
- (D) Wrong: their `.grad` stayed `None`.

</details>

**Q92 (single).** DoRA decomposes a weight into

- (A) sign and exponent
- (B) a per-row magnitude vector and a normalised direction, applying LoRA to the direction
- (C) two orthogonal matrices
- (D) a bias and a scale

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) No.
- (B) Correct (Exercise 21.10): equal to the base at initialisation, 208 trainable parameters for $r=4$, 32→16.
- (C) That is SVD/orthogonal fine-tuning.
- (D) No.

</details>

**Q93 (multiple — select all that apply).** Statements about memory in PEFT:

- (A) optimizer states exist only for trainable parameters
- (B) activations of the frozen base still need memory during backpropagation
- (C) training 1% of parameters means using 1% of the memory
- (D) quantizing the frozen base (QLoRA) reduces weight memory

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: gradients must flow through the base to reach adapters.
- (C) Wrong: weights and activations dominate.
- (D) Correct.

</details>

## Part J — Sim-to-real adaptation and practice (Q94–Q100)

**Q94 (single).** The spectra model pretrained on simulations scored 0.953 on simulated data but 0.412 on the "experimental" domain. What happened?

- (A) Overfitting to the training set
- (B) Domain shift: different lineshape, background and noise broke the learned features
- (C) The experimental labels were wrong
- (D) The model was untrained

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Held-out simulations were fine.
- (B) Correct.
- (C) Labels were generated exactly.
- (D) It was trained.

</details>

**Q95 (multiple — select all that apply).** With 30 experimental labels:

- (A) training from scratch gave 0.592
- (B) retraining only the head gave 0.682
- (C) full fine-tuning gave 0.835
- (D) LoRA on all layers gave 0.831 with 2,775 trainable parameters

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Correct.

</details>

**Q96 (single).** Why did head-only training fall far short of full fine-tuning on the spectra?

- (A) The head was too small
- (B) The lineshape change requires the convolutional features themselves to adapt
- (C) Too few steps
- (D) The head had no bias

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Its size was adequate for 3 classes.
- (B) Correct; LoRA on every layer matched full fine-tuning.
- (C) Same steps for all methods.
- (D) It had a bias.

</details>

**Q97 (multiple — select all that apply).** Good practice in simulation-to-experiment transfer:

- (A) validate on real experimental data, never only on held-out simulations
- (B) randomise the simulator (lineshapes, backgrounds, noise)
- (C) assume fine-tuning recovers classes the simulator never produced
- (D) measure performance as a function of the number of experimental labels

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Correct.
- (B) Correct: domain randomisation.
- (C) Wrong: label shift cannot be fixed from a handful of labels.
- (D) Correct.

</details>

**Q98 (single).** In `peft`, which call corresponds to our `LoRALinear.merge()` applied to all adapted layers?

- (A) `get_peft_model`
- (B) `merge_and_unload`
- (C) `print_trainable_parameters`
- (D) `LoraConfig`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wraps a model with adapters.
- (B) Correct: folds $BA$ into the weights and removes the wrappers.
- (C) Only reports counts.
- (D) Configuration object.

</details>

**Q99 (multiple — select all that apply).** A closed-form ridge probe $W=(F^\top F+\lambda I)^{-1}F^\top Y$:

- (A) needs one linear solve and no learning-rate tuning
- (B) was faster than the Adam probe in Exercise 21.14
- (C) was slightly less accurate (0.687 vs 0.721) because least squares is not a classification loss
- (D) requires labels to be one-hot encoded

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Correct.
- (B) Correct.
- (C) Correct.
- (D) Correct: regression onto one-hot targets.

</details>

**Q100 (single).** You must adapt one 7-billion-parameter model to 50 customers' tasks on one GPU server. Which approach fits best?

- (A) 50 fully fine-tuned copies
- (B) one frozen base with 50 LoRA adapters (about 16 MiB each at $r=8$ on attention), loaded or batched per request
- (C) retraining from scratch per customer
- (D) linear probes only, regardless of accuracy

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) 50 × 13 GiB of weights.
- (B) Correct: small adapters, shared base, per-request switching (Worked example 21.2).
- (C) Far too expensive.
- (D) Often too weak when features must adapt.

</details>

## Score guide

| Score | Level |
|---|---|
| 90–100 | Mastery: you can build, diagnose and adapt self-supervised and parameter-efficient models |
| 75–89 | Strong: revisit the sections behind your wrong answers |
| 60–74 | Working knowledge: rerun Sections 21.3–21.5 and 21.8 and redo Exercises 21.5–21.12 |
| below 60 | Re-read [Chapter 21](../chapters/21-self-supervised-finetuning.md) with the code open, then retake the quiz |
