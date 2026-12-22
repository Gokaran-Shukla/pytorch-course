# Chapter 17 quiz — Graph neural networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions covering every concept section of [Chapter 17](../chapters/17-graph-neural-networks.md). "Single" questions have exactly one correct option; "multiple" questions have one or more correct options and you must select all of them. Commit to an answer before opening each explanation. Outputs quoted in questions and explanations were produced with PyTorch 2.x on CPU.

## Part A — Graphs as tensors (Q1–Q10)

**Q1 (single).** In the convention used in the chapter (and in PyG), what does `edge_index[:, k] = [j, i]` mean?

- (A) An edge from target $j$ to source $i$.
- (B) A message flows from source node $j$ to target node $i$.
- (C) Nodes $j$ and $i$ have the same label.
- (D) Entry $A_{ji}$ of the adjacency matrix is 1, meaning $i\to j$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: row 0 holds sources, row 1 targets.
- (B) Right: messages flow from `edge_index[0]` to `edge_index[1]`.
- (C) Wrong: edges say nothing about labels.
- (D) Wrong: the chapter stores this edge as $A_{ij}=1$ so that $(A\mathbf X)_i$ sums incoming neighbors.

</details>

**Q2 (single).** An undirected graph has 5 edges. How many columns does its `edge_index` have in the usual representation?

- (A) 5
- (B) 10
- (C) 25
- (D) 15

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: each undirected edge is stored as two directed edges.
- (B) Right: the chapter's triangle-plus-tail graph had shape `(2, 10)`.
- (C) Wrong: that is $N^2$ for $N=5$, the dense adjacency size.
- (D) Wrong: that would include 5 self-loops, which are not added by default.

</details>

**Q3 (multiple — select all that apply).** Which statements about `edge_index` are correct?

- (A) It should have dtype `torch.long`.
- (B) It must be on the same device as the node features it indexes.
- (C) Its memory is $O(E)$ rather than $O(N^2)$.
- (D) It must be sorted by source node.
- (E) It may contain duplicate edges unless you remove them.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: integer indices; `long` works everywhere.
- (B) Right: indexing a CUDA tensor with a CPU index raises a device error.
- (C) Right: two integers per edge.
- (D) Wrong: scatter-based aggregation works for any order (some fused kernels prefer sorted input, but it is not required).
- (E) Right: random edge lists can contain multi-edges, as Exercise 17.2 showed.

</details>

**Q4 (single).** What does `torch.bincount(torch.tensor([1, 1, 3]), minlength=6)` return?

- (A) `tensor([0, 2, 0, 1])`
- (B) `tensor([0, 2, 0, 1, 0, 0])`
- (C) `tensor([2, 1])`
- (D) `tensor([1, 1, 3, 0, 0, 0])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the result without `minlength`, which stops at the largest index.
- (B) Right: counts per index, padded to length 6. Always pass `minlength=N` when computing degrees, or isolated nodes at the end are dropped.
- (C) Wrong: bincount counts per index value, not per unique value.
- (D) Wrong: that is the input padded.

</details>

**Q5 (single).** Why does the chapter pass `edge_index.flip(0)` to `torch.sparse_coo_tensor` when building $A$?

- (A) Sparse tensors require sorted indices.
- (B) The sparse matrix uses (row, column) = (target $i$, source $j$) so that $A\mathbf X$ aggregates incoming neighbors.
- (C) To make the graph undirected.
- (D) To remove self-loops.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: `coalesce()` sorts; flipping is about orientation.
- (B) Right: row index = target, column index = source.
- (C) Wrong: flipping does not add reverse edges.
- (D) Wrong: unrelated.

</details>

**Q6 (multiple — select all that apply).** Which operations convert correctly between representations for a graph on $N$ nodes?

- (A) `A[edge_index[1], edge_index[0]] = 1` builds the dense adjacency with $A_{ij}=1$ for $j\to i$.
- (B) `rows, cols = A.nonzero(as_tuple=True); torch.stack([cols, rows])` recovers `edge_index`.
- (C) `torch.unique(edge_index, dim=1)` removes duplicate edges.
- (D) `edge_index.T` is the reversed graph.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: rows of $A$ are targets and columns sources, so this assignment writes the edge $j\to i$ into $A_{ij}$.
- (B) Right: for $A_{ij}$, rows are targets and columns sources, so sources come first in the stack.
- (C) Right: unique columns.
- (D) Wrong: `.T` gives shape `(E, 2)`, a different layout; the reversed graph is `edge_index.flip(0)`.

</details>

**Q7 (single).** A graph with self-loops added and duplicates removed had 15 edges for 5 nodes and 10 original directed edges. Why 15?

- (A) 10 + 5 self-loops, with the deliberately duplicated edges removed by `torch.unique`.
- (B) $3\times5$.
- (C) Self-loops count double.
- (D) `torch.unique` adds edges.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: 10 original directed edges plus one self-loop per node; the two re-appended edges are exact duplicates and disappear.
- (B) Wrong: coincidence of arithmetic, not the reason.
- (C) Wrong: a self-loop $(i,i)$ is one column.
- (D) Wrong: it only removes duplicates.

</details>

**Q8 (multiple — select all that apply).** Which are reasons to prefer COO edge lists over dense adjacency matrices for large graphs?

- (A) Memory is proportional to the number of edges.
- (B) Message passing cost is proportional to $E$ rather than $N^2$.
- (C) Dense matrices cannot represent directed graphs.
- (D) Edge features attach naturally to columns of `edge_index`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: two integers per edge instead of $N^2$ entries.
- (B) Right: one message per edge.
- (C) Wrong: a non-symmetric dense matrix represents a directed graph.
- (D) Right: `edge_attr[k]` belongs to column `k`.

</details>

**Q9 (single).** For an undirected graph, why do orientation bugs (mixing up source and target) often go unnoticed?

- (A) PyTorch fixes the orientation automatically.
- (B) Every edge is present in both directions, so swapping the rows gives the same edge set.
- (C) Orientation only matters on GPU.
- (D) Undirected graphs have no self-loops.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: no automatic fix exists.
- (B) Right: the bug appears only when a directed graph is used.
- (C) Wrong: the device is irrelevant.
- (D) Wrong: unrelated.

</details>

**Q10 (single).** What does `torch.sparse.mm(A_sp, x)` compute when `A_sp` is the sparse adjacency of 17.1?

- (A) The element-wise product of $A$ and $\mathbf x$.
- (B) The same as the dense product `A @ x`, i.e. the sum of incoming neighbor features.
- (C) The degree vector.
- (D) The Laplacian applied to $\mathbf x$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is a matrix product.
- (B) Right: the chapter checked `torch.allclose(torch.sparse.mm(A_sp, x), A @ x)`.
- (C) Wrong: degrees are $A\mathbf 1$.
- (D) Wrong: the Laplacian is $D-A$.

</details>

## Part B — Message passing with gather and scatter (Q11–Q22)

**Q11 (single).** What does this print?

```python
# no-check
import torch
x = torch.zeros(3); idx = torch.tensor([0, 0, 2])
x[idx] += 1
print(x)
```

- (A) `tensor([2., 0., 1.])`
- (B) `tensor([1., 0., 1.])`
- (C) `tensor([1., 1., 1.])`
- (D) An error about duplicate indices.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is what `index_add_` gives.
- (B) Right: advanced-index assignment does not accumulate duplicates; index 0 receives a single "+1". This is why message passing must use `index_add_`, `index_put_(..., accumulate=True)` or `scatter_add_`.
- (C) Wrong: index 1 is not touched.
- (D) Wrong: no error is raised, which makes the bug silent.

</details>

**Q12 (single).** What does `torch.zeros(3).index_add_(0, torch.tensor([0, 0, 2]), torch.ones(3))` return?

- (A) `tensor([1., 0., 1.])`
- (B) `tensor([2., 0., 1.])`
- (C) `tensor([1., 1., 1.])`
- (D) `tensor([3., 0., 0.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: duplicates accumulate with `index_add_`.
- (B) Right: two contributions to index 0, one to index 2.
- (C) Wrong: values go to the indexed positions only.
- (D) Wrong: index 2 receives its own value.

</details>

**Q13 (multiple — select all that apply).** Which calls correctly sum messages `msg` `(E, F)` into nodes `dst` `(E,)`?

- (A) `torch.zeros(N, F).index_add_(0, dst, msg)`
- (B) `torch.zeros(N, F).index_put_((dst,), msg, accumulate=True)`
- (C) `torch.zeros(N, F).scatter_add_(0, dst.unsqueeze(1).expand(-1, F), msg)`
- (D) `out = torch.zeros(N, F); out[dst] = msg`
- (E) `torch.zeros(N, F).scatter_reduce_(0, dst.unsqueeze(1).expand(-1, F), msg, "sum")`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: the chapter's choice.
- (B) Right: `accumulate=True` sums duplicates.
- (C) Right: `scatter_add_` needs an index of the same shape as `msg`.
- (D) Wrong: plain assignment keeps one value per duplicate index (which one is unspecified).
- (E) Right: `"sum"` with the default `include_self=True` adds to the zeros.

</details>

**Q14 (multiple — select all that apply).** In message passing with `src, dst = edge_index`, which statements about `x[src]` are correct?

- (A) It gathers one row of source features per edge, giving an `(E, F)` tensor.
- (B) It is equivalent to `x.index_select(0, src)`.
- (C) It scatters messages to their targets.
- (D) A node with out-degree $k$ appears $k$ times in it.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the gather step.
- (B) Right: same values (and the same backward, a scatter-add).
- (C) Wrong: scattering is the reduction step, done with `index_add_` or `scatter_reduce`.
- (D) Right: one row per outgoing edge.

</details>

**Q15 (multiple — select all that apply).** Why does autograd handle message passing without special code?

- (A) The backward of a gather (`index_select`) is a scatter-add.
- (B) The backward of `index_add_` is a gather.
- (C) PyTorch converts graphs to dense matrices internally.
- (D) `scatter_reduce` with `"amax"` routes the gradient to the selected maximum (split among ties).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: gradients of repeated rows are summed.
- (B) Right: each message's gradient is read from its target's gradient.
- (C) Wrong: nothing is densified.
- (D) Right: with two tied maxima, each receives 0.5 of the gradient (checked: `tensor([0.5, 0.5, 0.0])`).

</details>

**Q16 (single).** With `include_self=False`, what does `scatter_reduce(..., "amax")` give a node with no incoming edges?

- (A) $-\infty$
- (B) The initial value of the output tensor (zeros in the chapter).
- (C) NaN
- (D) It raises an error.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: untouched rows keep their initial values.
- (B) Right: the isolated node printed `[0.0, 0.0]` for sum, mean and max.
- (C) Wrong: no division or invalid operation happens.
- (D) Wrong: no error.

</details>

**Q17 (single).** What does `torch.zeros(3).scatter_reduce(0, torch.tensor([0, 0, 2]), torch.tensor([5., -1., 2.]), "mean", include_self=True)` return?

- (A) `tensor([2.0, 0.0, 2.0])`
- (B) `tensor([1.3333, 0.0000, 1.0000])`
- (C) `tensor([4.0, 0.0, 2.0])`
- (D) `tensor([5.0, 0.0, 2.0])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would be the mean without the initial zeros.
- (B) Right: with `include_self=True` the existing 0 takes part in the mean: $(0+5-1)/3=1.333$ and $(0+2)/2=1.0$. For neighbor means use `include_self=False`.
- (C) Wrong: that is the sum.
- (D) Wrong: that is the max.

</details>

**Q18 (multiple — select all that apply).** In the chapter's 5-node example, node 3 has neighbors 2 and 4 with features $[4,5]$ and $[8,9]$. Which aggregations are correct?

- (A) sum: $[12,14]$
- (B) mean: $[6,7]$
- (C) max: $[8,9]$
- (D) mean: $[12,14]/3$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $[4,5]+[8,9]$.
- (B) Right: divided by in-degree 2.
- (C) Right: element-wise maximum.
- (D) Wrong: node 3 has two neighbors, not three.

</details>

**Q19 (single).** Which relabeling correctly tests permutation equivariance when node features are permuted as `x[perm]`?

- (A) `perm[edge_index]`
- (B) `inv[edge_index]` where `inv[perm] = arange(N)`
- (C) `edge_index` unchanged
- (D) `edge_index[:, perm]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it maps new labels to old, the wrong direction; the test fails even for a correct layer.
- (B) Right: old node `perm[k]` becomes new node `k`, so every old index $j$ must become `inv[j]`.
- (C) Wrong: the edges would now connect different nodes.
- (D) Wrong: permuting edge columns does not relabel nodes.

</details>

**Q20 (multiple — select all that apply).** Which statements about determinism of scatter operations are correct?

- (A) On CUDA, `index_add_` uses atomic adds whose order can vary between runs.
- (B) Float addition is not associative, so order changes the last bits.
- (C) `torch.use_deterministic_algorithms(True)` makes PyTorch use deterministic implementations or raise an error.
- (D) On CPU these operations are deterministic.
- (E) Using float64 makes GPU scatters bitwise deterministic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: atomic additions complete in a scheduling-dependent order.
- (B) Right: Exercise 17.14 got 5 distinct float32 sums from 5 orders.
- (C) Right: it switches to deterministic kernels where they exist and errors otherwise.
- (D) Right, as the chapter states.
- (E) Wrong: float64 reduces the size of differences but does not make the order fixed.

</details>

**Q21 (single).** In the SAGE layer test with identical weights, node 4 (one neighbor) printed the same value for sum, mean and max aggregation. Why?

- (A) Because node 4 is isolated.
- (B) The sum, mean and max of a single vector are that vector.
- (C) Because the weights were zero.
- (D) Because max aggregation is disabled for leaves.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: node 4 has one neighbor (node 3).
- (B) Right: the aggregators differ only for multisets with more than one element (node 2 gave three different values).
- (C) Wrong: weights were random but shared across the three layers.
- (D) Wrong: no such rule.

</details>

**Q22 (multiple — select all that apply).** Which belong to the general MPNN scheme $\mathbf h_i'=\gamma(\mathbf h_i,\bigoplus_j\phi(\mathbf h_i,\mathbf h_j,\mathbf e_{ji}))$?

- (A) $\phi$ is a message function applied per edge.
- (B) $\bigoplus$ must be permutation-invariant.
- (C) $\gamma$ is an update function per node.
- (D) $\bigoplus$ must be a sum.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: it computes one message per edge from the endpoint features and edge features.
- (B) Right: otherwise the layer depends on neighbor order.
- (C) Right: it combines each node's old state with its aggregated messages.
- (D) Wrong: mean, max and attention-weighted sums are also used.

</details>

## Part C — GCN and over-smoothing (Q23–Q34)

**Q23 (single).** What is the GCN propagation rule?

- (A) $\mathbf H'=\sigma(A\mathbf H\mathbf W)$
- (B) $\mathbf H'=\sigma(\hat D^{-1/2}\hat A\hat D^{-1/2}\mathbf H\mathbf W)$ with $\hat A=A+I$
- (C) $\mathbf H'=\sigma(D^{-1}A\mathbf H)$
- (D) $\mathbf H'=\sigma(L\mathbf H\mathbf W)$ with $L=D-A$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: unnormalized; magnitudes scale with degree and the node's own feature is ignored.
- (B) Right: symmetric normalization with self-loops (Kipf and Welling, 2017).
- (C) Wrong: random-walk normalization without self-loops or weights.
- (D) Wrong: the Laplacian itself is not the GCN operator.

</details>

**Q24 (single).** On a path 0–1–2 with self-loops added, what is the GCN weight of the message from node 0 to node 1?

- (A) $1/2$
- (B) $1/\sqrt6\approx0.408$
- (C) $1/3$
- (D) $1$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would be $1/\hat d_0$.
- (B) Right: $\hat d_0=2$, $\hat d_1=3$, weight $1/\sqrt{\hat d_0\hat d_1}=1/\sqrt6$.
- (C) Wrong: that would be $1/\hat d_1$ (random-walk normalization).
- (D) Wrong: GCN normalizes.

</details>

**Q25 (multiple — select all that apply).** Why does the renormalization trick (self-loops before normalizing) help?

- (A) It includes the node's own feature in its update.
- (B) It shrinks the operator's spectrum away from $-1$, avoiding oscillation under repeated application.
- (C) It makes the graph connected.
- (D) For a 2-regular graph it maps eigenvalues $\lambda$ to $(2\lambda+1)/3$, i.e. into $[-1/3,1]$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the self-loop adds the node itself to its neighborhood.
- (B) Right: Exercise 17.4's bipartite cycle oscillated without self-loops.
- (C) Wrong: isolated nodes stay isolated (with a self-loop).
- (D) Right: $(2\lambda+1)/3$ in terms of the normalized adjacency eigenvalue $\lambda\in[-1,1]$; the exercise printed $-0.333$ to $1.0$.

</details>

**Q26 (single).** In the chapter's SBM experiment, why did the GCN (test accuracy 0.855) beat the MLP (0.350) with the same 30 labels?

- (A) The GCN has many more parameters.
- (B) Homophily: neighbors mostly share the class, so averaging over neighbors denoises the weak features.
- (C) The GCN saw the test labels.
- (D) The MLP was not trained.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: parameter counts are similar.
- (B) Right: 87.5% of edges connect same-community nodes.
- (C) Wrong: only training labels enter the loss (test nodes are present in the graph, which is the transductive setting).
- (D) Wrong: both were trained 200 epochs.

</details>

**Q27 (multiple — select all that apply).** On a heterophilous graph (edges mostly between different classes), which are true?

- (A) Plain GCN can do worse than an MLP.
- (B) Separate self and neighbor weights (SAGE-style) can help.
- (C) Homophily is required for message passing to run.
- (D) Combining representations from different hops can help.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: averaging mixes classes.
- (B) Right: the model can then weight its own feature differently.
- (C) Wrong: it runs; it just may not help.
- (D) Right: hops of different distances carry different (and differently mixed) class information.

</details>

**Q28 (single).** In `GCNLayer`, why apply the linear map before the scatter?

- (A) Because $\hat A_{\text{norm}}(\mathbf X\mathbf W)$ differs from $(\hat A_{\text{norm}}\mathbf X)\mathbf W$.
- (B) The result is the same by associativity, but narrower messages are cheaper to move when $f_{\text{out}}<f_{\text{in}}$.
- (C) Scatter only works on 1-D tensors.
- (D) To avoid self-loops.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: matrix products are associative.
- (B) Right: $\hat A(XW)=(\hat AX)W$, but the gather/scatter cost scales with the message width.
- (C) Wrong: `index_add_` works on rows of 2-D tensors.
- (D) Wrong: unrelated.

</details>

**Q29 (single).** What does repeated application of $\hat A_{\text{norm}}$ converge to on a connected non-bipartite graph?

- (A) Zero.
- (B) A rank-one matrix where each node's feature is proportional to $\sqrt{\hat d_i}$ times a common vector.
- (C) The identity.
- (D) The input features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the eigenvalue 1 component survives.
- (B) Right: the top eigenvector is $\propto\sqrt{\hat d}$; all node-specific information disappears (over-smoothing).
- (C) Wrong: the operator is not idempotent.
- (D) Wrong: features are mixed.

</details>

**Q30 (multiple — select all that apply).** In the over-smoothing experiment, which observations were made?

- (A) The Dirichlet energy decreased monotonically with $K$.
- (B) Class separation first increased (to 10.17 at $K=2$) and then collapsed (0.016 at $K=64$).
- (C) The top three eigenvalues equal 1 because the graph had one giant component and two isolated nodes.
- (D) Over-smoothing happens only with ReLU.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: each propagation step removes high-frequency (edge-varying) components.
- (B) Right: a little smoothing denoises, a lot erases information.
- (C) Right: eigenvalue 1 appears once per connected component.
- (D) Wrong: the experiment used pure linear propagation.

</details>

**Q31 (single).** The community eigenvalues were about 0.898 and 0.886. Roughly how much of those modes survives after 64 propagation steps?

- (A) About 90%
- (B) About 18%
- (C) About $10^{-3}$
- (D) Exactly zero

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that is after one step.
- (B) Wrong: that is roughly after 16 steps.
- (C) Right: $0.9^{64}\approx10^{-3}$, matching the collapse of class separation.
- (D) Wrong: it decays geometrically, never exactly to zero.

</details>

**Q32 (multiple — select all that apply).** Which are remedies for over-smoothing?

- (A) Using few layers (2–4) for node classification.
- (B) Residual or initial-residual connections (GCNII).
- (C) APPNP-style propagation with a teleport probability.
- (D) Jumping-knowledge concatenation of all layers.
- (E) Stacking 64 plain GCN layers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: few propagation steps keep features from being averaged away.
- (B) Right: skip connections reinject earlier, less smoothed representations.
- (C) Right: Exercise 17.9 kept separation at 5.846 after 64 steps with $\alpha=0.1$.
- (D) Right: the readout can use whichever depth is most informative.
- (E) Wrong: that is the problem.

</details>

**Q33 (single).** Why does the training loop of 17.3 compute the loss only on `train_mask` while running the model on the whole graph?

- (A) Because PyTorch cannot run on subsets of nodes.
- (B) Semi-supervised node classification: all nodes provide structure and features for message passing, but only training labels may be used.
- (C) To make training faster.
- (D) Because validation nodes have no features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: subgraphs are possible.
- (B) Right: this is the transductive setting.
- (C) Wrong: the forward pass covers all nodes anyway.
- (D) Wrong: all nodes have features.

</details>

**Q34 (multiple — select all that apply).** The GCN normalization weights $1/\sqrt{\hat d_i\hat d_j}$ depend only on the graph. Which consequences follow?

- (A) For a fixed graph they can be computed once and cached.
- (B) They must be recomputed after every optimizer step.
- (C) They receive no gradient, since they do not depend on parameters.
- (D) For mini-batches of different graphs they must be computed per batch.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: PyG's `cached=True`.
- (B) Wrong: parameters do not enter them.
- (C) Right: they are constants in the computational graph.
- (D) Right: each batch has a different (block-diagonal) graph.

</details>

## Part D — Graph attention (Q35–Q43)

**Q35 (single).** In GAT, over which set is the softmax for $\alpha_{ij}$ taken?

- (A) Over all nodes of the graph.
- (B) Over the neighbors of target node $i$ (plus itself if self-loops are added).
- (C) Over all edges of the graph.
- (D) Over attention heads.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would be full attention (a graph transformer).
- (B) Right: a segment softmax over incoming edges.
- (C) Wrong: weights are normalized per target.
- (D) Wrong: each head has its own softmax.

</details>

**Q36 (multiple — select all that apply).** How does the chapter implement a numerically stable segment softmax?

- (A) Compute the per-target maximum with `scatter_reduce(..., "amax")`.
- (B) Subtract it from each edge score before `exp`.
- (C) Sum the exponentials per target with `index_add_`.
- (D) Divide each edge's exponential by its target's sum.
- (E) Use `torch.softmax` over the whole edge list.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: the maximum per target node, via `scatter_reduce(..., "amax")`.
- (B) Right: subtracting it keeps every exponent at most 0; scores of 1000 and 1001 gave 0.2689 and 0.7311 without overflow.
- (C) Right: the per-node denominators.
- (D) Right: normalizes the weights into each node to sum to 1.
- (E) Wrong: that normalizes across all edges, not per node.

</details>

**Q37 (single).** Why split $\mathbf a=[\mathbf a_{\text{dst}};\mathbf a_{\text{src}}]$ in a GAT implementation?

- (A) It changes the model.
- (B) $\mathbf a^\top[\mathbf W\mathbf h_i\|\mathbf W\mathbf h_j]=\mathbf a_{\text{dst}}^\top\mathbf W\mathbf h_i+\mathbf a_{\text{src}}^\top\mathbf W\mathbf h_j$, so one scalar per node is computed and gathered per edge, avoiding an $(E,2F)$ concatenation.
- (C) It is required for multi-head attention.
- (D) It makes attention dynamic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is an identical computation.
- (B) Right: cheaper and less memory.
- (C) Wrong: heads are independent of this trick.
- (D) Wrong: it is exactly what makes GAT "static" (Q38).

</details>

**Q38 (single).** What is the "static attention" limitation of the original GAT?

- (A) Attention weights cannot be learned.
- (B) The ranking of neighbors by score is the same for every query node, because the query term is a shared shift and LeakyReLU is monotone.
- (C) Attention ignores edge features.
- (D) It cannot use multiple heads.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: $\mathbf a$ and $\mathbf W$ are learned.
- (B) Right: Exercise 17.5 printed the same argmax (node 5) for every query except node 5 itself.
- (C) Wrong: that is a separate design choice.
- (D) Wrong: GAT has multi-head attention.

</details>

**Q39 (multiple — select all that apply).** Which statements about GATv2 are true?

- (A) It applies the nonlinearity before the dot product with $\mathbf a$.
- (B) Its neighbor ranking can depend on the query node.
- (C) It has no learnable parameters.
- (D) It was proposed by Brody, Alon and Yahav (2022).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: $e_{ij}=\mathbf a^\top\mathrm{LeakyReLU}(\cdot)$ instead of LeakyReLU of a dot product.
- (B) Right: the exercise's GATv2 argmaxes varied across rows.
- (C) Wrong: it learns $\mathbf a$ and the weight matrices, like GAT.
- (D) Right: "How attentive are graph attention networks?" (ICLR 2022).

</details>

**Q40 (single).** A 2-head GAT layer with `f_out=4` and `concat=True` maps 5 nodes with 6 features to what output shape?

- (A) `(5, 4)`
- (B) `(5, 8)`
- (C) `(5, 2, 4)`
- (D) `(10, 4)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that would be averaging heads (`concat=False`).
- (B) Right: heads are concatenated, $2\times4=8$.
- (C) Wrong: the layer reshapes to `(N, H*F)`.
- (D) Wrong: nodes are not duplicated.

</details>

**Q41 (single).** In the chapter's GAT test, `alpha` had shape `(15, 2)`. Where does 15 come from?

- (A) 5 nodes × 3 neighbors.
- (B) 10 directed edges plus 5 self-loops.
- (C) 15 heads.
- (D) $\binom{6}{2}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: degrees differ per node.
- (B) Right: the layer adds self-loops before attending.
- (C) Wrong: there are 2 heads.
- (D) Wrong: coincidence.

</details>

**Q42 (multiple — select all that apply).** Why should attention weights not be read uncritically as explanations?

- (A) Values, other heads and later layers also shape the output.
- (B) Attention weights can be changed substantially without changing predictions.
- (C) Attention weights always sum to more than 1.
- (D) Gradient- or perturbation-based attributions are often more faithful.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the output is $\sum_j\alpha_{ij}\mathbf W\mathbf h_j$ combined across heads and layers, not $\alpha$ alone.
- (B) Right: different attention patterns can produce the same prediction.
- (C) Wrong: they sum to 1 per node and head.
- (D) Right: they measure the effect of inputs on the output directly.

</details>

**Q43 (single).** What did the chapter compare the segment softmax against to verify it?

- (A) PyG's `GATConv`.
- (B) A dense masked softmax over the adjacency matrix (with self-loops).
- (C) A finite-difference check.
- (D) A uniform attention baseline.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: PyG is not installed.
- (B) Right: `torch.allclose(out, dense_out)` printed `True`.
- (C) Wrong: no derivatives were checked.
- (D) Wrong: no uniform baseline was used; the check was exact agreement with a dense implementation.

</details>

## Part E — Expressive power: WL and GIN (Q44–Q55)

**Q44 (single).** What is the upper bound on the distinguishing power of message-passing GNNs?

- (A) The 3-WL test.
- (B) The 1-WL (color refinement) test.
- (C) Graph isomorphism itself.
- (D) There is no bound.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: higher-order GNNs are needed for that.
- (B) Right: Xu et al. (2019), Morris et al. (2019).
- (C) Wrong: MPNNs cannot solve isomorphism in general.
- (D) Wrong: the 1-WL bound is a theorem (Xu et al., 2019; Morris et al., 2019).

</details>

**Q45 (multiple — select all that apply).** Which pairs cannot be distinguished by 1-WL?

- (A) One hexagon versus two disjoint triangles.
- (B) Decalin versus bicyclopentyl carbon skeletons.
- (C) A 4-node star versus a 4-node path.
- (D) Any two 3-regular graphs with the same number of nodes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: both 2-regular on 6 nodes.
- (B) Right: Exercise 17.6.
- (C) Wrong: their degree multisets differ ({3,1,1,1} vs {2,2,1,1}).
- (D) Right: all nodes keep one color forever.

</details>

**Q46 (single).** Which aggregator cannot distinguish the neighbor multisets $\{a,b\}$ and $\{a,a,b,b\}$?

- (A) Sum
- (B) Mean
- (C) Sum followed by an MLP
- (D) Concatenation of sum and count

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: sums differ by a factor of 2.
- (B) Right: same proportions give the same mean (max fails too).
- (C) Wrong: the sums already differ.
- (D) Wrong: counts differ.

</details>

**Q47 (multiple — select all that apply).** For $\{a,b\}$ versus $\{a,a,b\}$ with $a=(1,0)$, $b=(0,1)$, which aggregators differ?

- (A) Sum
- (B) Mean
- (C) Max

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B.**

- (A) Right: $(1,1)$ vs $(2,1)$.
- (B) Right: $(0.5,0.5)$ vs $(0.667,0.333)$.
- (C) Wrong: both have the same distinct elements, so the max is $(1,1)$.

</details>

**Q48 (single).** What is the GIN update?

- (A) $\mathbf h_i'=\max_j\mathbf h_j$
- (B) $\mathbf h_i'=\mathrm{MLP}\big((1+\epsilon)\mathbf h_i+\sum_j\mathbf h_j\big)$
- (C) $\mathbf h_i'=\frac{1}{d_i}\sum_j\mathbf W\mathbf h_j$
- (D) $\mathbf h_i'=\sigma(\alpha_{ij}\mathbf W\mathbf h_j)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: max aggregation is less expressive.
- (B) Right: sum aggregation plus an injective-enough MLP.
- (C) Wrong: mean aggregation (GCN/SAGE-like).
- (D) Wrong: attention.

</details>

**Q49 (single).** What is the role of $\epsilon$ in GIN?

- (A) It is the learning rate.
- (B) It lets the update distinguish the node's own feature from the sum of its neighbors.
- (C) It is the dropout rate.
- (D) It controls the number of layers.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the learning rate belongs to the optimizer, not to the layer.
- (B) Right: with $\epsilon=0$ and certain features, "self" and "neighbor" contributions could coincide.
- (C) Wrong: GIN's update has no dropout parameter called $\epsilon$.
- (D) Wrong: depth is the number of stacked GIN layers.

</details>

**Q50 (multiple — select all that apply).** A random two-layer GIN gave identical embeddings for the hexagon and the two triangles. Which conclusions are justified?

- (A) No amount of training can make an MPNN on these inputs separate them.
- (B) The result follows from 1-WL assigning identical colors.
- (C) GIN is buggy.
- (D) Adding geometric or structural features can break the tie.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: any MPNN is bounded by 1-WL.
- (B) Right: equal 1-WL colors at every round imply equal MPNN embeddings.
- (C) Wrong: it is doing exactly what theory predicts.
- (D) Right: e.g. cycle counts, distances, positional encodings.

</details>

**Q51 (single).** Why must 1-WL be run **jointly** on two graphs (as one disjoint union) when comparing them?

- (A) Because 1-WL only works on connected graphs.
- (B) So that the same color number means the same signature in both graphs; separately built palettes can assign equal numbers to different signatures.
- (C) To make it faster.
- (D) It does not matter.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: disconnected graphs are fine.
- (B) Right: in Exercise 17.6 the cycle-feature comparison is only correct with a shared palette.
- (C) Wrong: speed is similar.
- (D) Wrong: it can give wrong answers.

</details>

**Q52 (multiple — select all that apply).** Exercise 17.6 used the diagonal of $A^k$ as node features. Which are correct?

- (A) It counts closed walks of length $k$ starting at each node.
- (B) Odd $k$ gives zero on bipartite graphs such as decalin's skeleton.
- (C) With these features, 1-WL distinguishes decalin from bicyclopentyl.
- (D) These features depend on node numbering.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $(A^k)_{ii}$ sums over all walks of length $k$ from $i$ back to $i$.
- (B) Right: closed 5-walks were all 0 for decalin and 2 for bicyclopentyl's atoms.
- (C) Right: the joint refinement printed `True`.
- (D) Wrong: they are permutation-equivariant.

</details>

**Q53 (single).** Why is a node index (`torch.arange(N)`) a bad input feature?

- (A) It is too small.
- (B) It breaks permutation equivariance: the same graph with a different numbering gets a different prediction.
- (C) It cannot be stored as float.
- (D) It slows down training.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the scale could be normalized; the problem is that the feature depends on an arbitrary numbering.
- (B) Right: Exercise 17.8 printed −0.1232 vs +0.2625 for the same graph.
- (C) Wrong: an index converts to float without difficulty.
- (D) Wrong: speed is not the issue.

</details>

**Q54 (multiple — select all that apply).** Which methods can lift GNN expressivity beyond 1-WL?

- (A) Random-walk or Laplacian positional encodings.
- (B) Subgraph GNNs.
- (C) Higher-order ($k$-WL-inspired) GNNs.
- (D) Replacing sum aggregation with mean aggregation.
- (E) Substructure counts (cycles, cliques) as features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: they give nodes coordinates that distinguish structurally different positions.
- (B) Right: marking one node per copy breaks the symmetry that defeats 1-WL.
- (C) Right: they refine colors of $k$-tuples instead of single nodes.
- (D) Wrong: mean is *less* expressive.
- (E) Right: counts of cycles or cliques are invariants that 1-WL cannot compute.

</details>

**Q55 (single).** Laplacian eigenvectors used as positional encodings have a sign ambiguity. What does that mean in practice?

- (A) Eigenvalues can be negative.
- (B) If $\mathbf u$ is an eigenvector so is $-\mathbf u$; models must be trained with random sign flips or made sign-invariant.
- (C) They change with the learning rate.
- (D) They are always zero.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: Laplacian eigenvalues are non-negative, and this is not the ambiguity.
- (B) Right: an arbitrary sign choice would otherwise leak into predictions.
- (C) Wrong: they are computed from the graph alone, before training.
- (D) Wrong: only the constant eigenvector of a connected graph has eigenvalue 0; the others are informative.

</details>

## Part F — Batching graphs and pooling (Q56–Q65)

**Q56 (single).** How are several small graphs batched in the chapter?

- (A) Padded to the largest graph with masks.
- (B) As one big disconnected graph: concatenated features, offset edge indices and a `batch` vector.
- (C) Processed one at a time in a Python loop.
- (D) Converted to dense adjacency tensors of equal size.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: possible but wasteful.
- (B) Right: the adjacency is block-diagonal, so graphs never mix.
- (C) Wrong: slow.
- (D) Wrong: that is padding.

</details>

**Q57 (single).** Graphs of sizes 8, 5, 8 and 5 are batched. What offsets are added to their edge indices?

- (A) 0, 8, 13, 21
- (B) 8, 13, 21, 26
- (C) 0, 5, 10, 15
- (D) 0, 0, 0, 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: `cumsum(sizes) - sizes`, the number of nodes before each graph.
- (B) Wrong: those are the cumulative sums (end positions).
- (C) Wrong: ignores the sizes.
- (D) Wrong: that is the forgotten-offset bug.

</details>

**Q58 (multiple — select all that apply).** Which checks or constructions are correct for a batch?

- (A) `batch = torch.repeat_interleave(torch.arange(B), sizes)`.
- (B) `torch.equal(batch[src], batch[dst])` must hold.
- (C) Sum pooling: `torch.zeros(B, F).index_add_(0, batch, h)`.
- (D) Mean pooling divides the sum by `torch.bincount(batch, minlength=B)`.
- (E) The number of graphs equals `len(batch)`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: one graph id per node, repeated by graph size.
- (B) Right: no edge may cross graphs.
- (C) Right: rows of `h` are added into the row of their graph.
- (D) Right: node counts per graph.
- (E) Wrong: `len(batch)` is the number of nodes.

</details>

**Q59 (single).** What happens if you forget the offsets when concatenating edge lists?

- (A) PyTorch raises an error.
- (B) Every graph's edges point into the first graph's nodes, and the model trains silently on nonsense.
- (C) Nothing, offsets are optional.
- (D) Pooling fails.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the indices are in range, so no error.
- (B) Right: the classic silent bug.
- (C) Wrong: without offsets, the edge indices of later graphs refer to nodes of the first graph.
- (D) Wrong: pooling runs, on wrong embeddings.

</details>

**Q60 (single).** Pooling a constant node feature of 1 over graphs of sizes 8, 5, 8, 5 gives what with sum and with mean pooling?

- (A) Sum `[1, 1, 1, 1]`, mean `[8, 5, 8, 5]`
- (B) Sum `[8, 5, 8, 5]`, mean `[1, 1, 1, 1]`
- (C) Both `[8, 5, 8, 5]`
- (D) Both `[1, 1, 1, 1]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: reversed.
- (B) Right: only the sum sees graph size.
- (C) Wrong: mean pooling divides by the graph size and gives 1.
- (D) Wrong: sum pooling adds one per node and gives the sizes.

</details>

**Q61 (multiple — select all that apply).** Match pooling to target type. Which pairings are sensible?

- (A) Sum pooling for total energy (extensive).
- (B) Mean pooling for energy per atom (intensive).
- (C) Max pooling for "does the graph contain a given motif?".
- (D) Mean pooling for total charge of a molecule.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: Section 17.7 showed sum MAE 1.03 vs mean 3.56.
- (B) Right: Worked Example 17.3.
- (C) Right: Exercise 17.10 (max 1.000 vs sum 0.530).
- (D) Wrong: total charge is extensive.

</details>

**Q62 (single).** In Exercise 17.10, rings and chains-with-chord have exactly one edge per node. Why does this hurt sum pooling?

- (A) Sum pooling cannot be differentiated.
- (B) By the handshake lemma $\sum_i\deg(i)=2E=2n$ in both classes, so the sum of any affine function of degree is identical; only a weak nonlinear signal remains.
- (C) Rings have no edges.
- (D) Sum pooling ignores node features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: sum pooling is linear and differentiable everywhere.
- (B) Right: an ill-conditioned problem; the run stayed near chance.
- (C) Wrong: rings have $n$ edges, one per node.
- (D) Wrong: it sums the (learned) node features.

</details>

**Q63 (multiple — select all that apply).** Which statements about attention pooling $\mathbf g=\sum_i\mathrm{softmax}_i(\mathbf w^\top\mathbf h_i)\mathbf h_i$ (softmax per graph) are true?

- (A) The weights sum to 1 within each graph.
- (B) It is invariant to permuting nodes (with their `batch` entries).
- (C) It needs a per-graph segment softmax.
- (D) It is extensive like sum pooling.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: they come from a softmax over each graph's nodes.
- (B) Right: Exercise 17.3.
- (C) Right: each graph's scores are normalized separately, exactly like GAT's per-node softmax.
- (D) Wrong: it is a weighted average, intensive like mean pooling.

</details>

**Q64 (single).** What does a custom `collate_fn` return to a `DataLoader` loop for graphs?

- (A) A list of separate graph dictionaries.
- (B) One merged batch (features, offset edges, `batch` vector, targets).
- (C) A dense padded tensor only.
- (D) Nothing; DataLoader cannot batch graphs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the input to collate.
- (B) Right: the collate function merges the items into one disconnected graph.
- (C) Wrong: padding is possible but is not what the chapter's collate does.
- (D) Wrong: a custom `collate_fn` is exactly the hook for this.

</details>

**Q65 (single).** In the chapter's MPNN for the synthetic molecules, why can sum of per-node contributions represent a sum over bonds?

- (A) Each bond appears as two directed edges, so each endpoint can carry half of the bond's energy.
- (B) Because bonds are nodes.
- (C) Because mean pooling was used.
- (D) Because the graph is complete.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: the atomic decomposition $E=\sum_i\varepsilon_i$.
- (B) Wrong: bonds are edges; atoms are nodes.
- (C) Wrong: sum pooling.
- (D) Wrong: trees.

</details>

## Part G — Edge features (Q66–Q70)

**Q66 (single).** How did the chapter's MPNN include bond order in messages?

- (A) It ignored it.
- (B) By concatenating $[\mathbf h_i\|\mathbf h_j\|\mathbf e_{ji}]$ and passing it through an MLP.
- (C) By multiplying node features by the bond order.
- (D) By adding extra nodes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: bond order entered every message through the concatenated `edge_attr`.
- (B) Right: the message MLP sees $[\mathbf h_i\|\mathbf h_j\|\mathbf e_{ji}]$.
- (C) Wrong: not in that model (though possible).
- (D) Wrong: no nodes were added; edge features live on the edges.

</details>

**Q67 (multiple — select all that apply).** When storing undirected edges with features, which are correct?

- (A) Both directed copies need the edge feature, e.g. `torch.cat([order, order])`.
- (B) `edge_attr` must have the same number of rows as `edge_index` has columns.
- (C) Edge features must be integers.
- (D) In a batch, `edge_attr` is concatenated in the same order as the offset edge lists.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: each undirected bond is stored as two directed edges, and each needs its feature.
- (B) Right: `edge_attr[k]` describes column `k` of `edge_index`.
- (C) Wrong: distances, for instance, are floats.
- (D) Right: otherwise features detach from their edges.

</details>

**Q68 (single).** Gilmer et al.'s original MPNN used an "edge network". What does it do?

- (A) It predicts edges.
- (B) It maps the edge feature to a matrix that multiplies $\mathbf h_j$ to form the message.
- (C) It removes edges.
- (D) It computes attention.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it produces messages, not edge predictions.
- (B) Right: an edge-conditioned linear map $A(\mathbf e_{ji})\mathbf h_j$.
- (C) Wrong: it does not change the graph.
- (D) Wrong: there is no softmax normalization over neighbors.

</details>

**Q69 (multiple — select all that apply).** Why did mean pooling fail on the synthetic bond-energy task?

- (A) The target is extensive.
- (B) Mean pooling divides by atom count and cannot see the size to multiply back.
- (C) The training loop had a bug.
- (D) For an intensive target, sum pooling would face the mirror-image problem.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: the energy grows with molecule size.
- (B) Right: the mean removes exactly the size information the target needs.
- (C) Wrong: the same loop trained the sum model well.
- (D) Right: it would have to learn to divide by $N$.

</details>

**Q70 (single).** In Worked Example 17.1 the dot-product decoder scores pairs. Why is a held-out edge removed from the message-passing graph?

- (A) To save memory.
- (B) Otherwise the encoder sees the edge it is asked to predict, leaking the answer.
- (C) Because dot products need directed edges.
- (D) It is not removed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the reason is leakage, not memory.
- (B) Right: the encoder would otherwise use the edge itself as evidence.
- (C) Wrong: the dot product $\mathbf z_i^\top\mathbf z_j$ is symmetric and needs no direction.
- (D) Wrong: `train_ei` excludes test edges.

</details>

## Part H — Geometric graphs and periodic boundary conditions (Q71–Q80)

**Q71 (single).** In an fcc lattice with lattice constant $a$, how many neighbors does each atom have within a cutoff slightly above $a/\sqrt2$?

- (A) 6
- (B) 8
- (C) 12
- (D) 18

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.**

- (A) Wrong: that is the second shell (at $a$) or simple cubic.
- (B) Wrong: bcc first shell.
- (C) Right: the chapter printed 12 at $r_c=3.0$ for $a=3.6$.
- (D) Wrong: first plus second shell.

</details>

**Q72 (multiple — select all that apply).** The chapter counted 12, 18 and 42 neighbors for cutoffs 3.0, 4.0, 4.6 ($a=3.6$). Which shell data are correct?

- (A) First shell: 12 at $a/\sqrt2=2.546$.
- (B) Second shell: 6 at $a=3.6$.
- (C) Third shell: 24 at $a\sqrt{3/2}=4.409$.
- (D) Third shell: 8 at $a\sqrt3$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $a/\sqrt2=3.6/1.414=2.546$.
- (B) Right: $12+6=18$.
- (C) Right: $18+24=42$.
- (D) Wrong: $a\sqrt3=6.24$ is far beyond 4.6.

</details>

**Q73 (single).** In the one-atom primitive fcc cell with $r_c=3.0$, how many edges did `radius_graph_pbc` find, and between which atoms?

- (A) 0, because self-edges are excluded.
- (B) 12, all from the atom to its own periodic images.
- (C) 6.
- (D) 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is the naive "no self-edges" bug; only the zero-shift self-pair is excluded.
- (B) Right: every neighbor is an image of the single atom.
- (C) Wrong: 6 is the second-shell count of fcc.
- (D) Wrong: every one of the 12 nearest neighbors is a distinct image.

</details>

**Q74 (multiple — select all that apply).** When is the minimum image convention valid?

- (A) Orthorhombic cell with cutoff less than half the shortest perpendicular cell width.
- (B) Any triclinic cell with any cutoff.
- (C) When each pair has at most one image within the cutoff.
- (D) Strongly sheared cells whose perpendicular width is less than twice the cutoff.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C.**

- (A) Right: then the nearest image is unique and lies within half a cell.
- (B) Wrong: Exercise 17.13 gave counts like 5 vs the exact 11.
- (C) Right: that is the condition it relies on.
- (D) Wrong: that is exactly when it fails.

</details>

**Q75 (single).** Why does each PBC edge store its integer shift vector $\mathbf n$?

- (A) To sort edges.
- (B) So the displacement $\mathbf r_j+\mathbf n\mathbf C-\mathbf r_i$ can be recomputed differentiably with respect to positions and cell (forces and stress).
- (C) Because PyTorch requires it.
- (D) To count atoms.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: sorting does not require shifts.
- (B) Right: forces need $\partial/\partial\mathbf r$ and stress needs $\partial/\partial\mathbf C$ of exactly this expression.
- (C) Wrong: PyTorch knows nothing about periodic images.
- (D) Wrong: atoms are counted from positions, not shifts.

</details>

**Q76 (single).** With `k=1` in `radius_graph_pbc`, what can go wrong?

- (A) Nothing.
- (B) If the cutoff exceeds the perpendicular width of the cell, neighbors two or more cells away are silently missed.
- (C) Self-pairs are included.
- (D) The function raises an error for large cutoffs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: neighbors two cells away can be missed silently.
- (B) Right: compute $k$ from the face distances $1/\|\mathbf b_m\|$.
- (C) Wrong: the zero-shift self-pair is excluded explicitly.
- (D) Wrong: it silently misses neighbors.

</details>

**Q77 (multiple — select all that apply).** How are the perpendicular widths of a cell with lattice vectors as rows of $\mathbf C$ computed?

- (A) $1/\|\mathbf b_m\|$ where $\mathbf b_m$ are the columns of $\mathbf C^{-1}$.
- (B) The lengths of the lattice vectors.
- (C) They can be much smaller than the lattice-vector lengths in skewed cells.
- (D) For the sheared cell of Exercise 17.13 one width was 0.486 while all vectors had length about 1.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) Right: the perpendicular distance between opposite faces is $1/\|\mathbf b_m\|$.
- (B) Wrong: lengths are not widths.
- (C) Right: shearing shrinks face distances while keeping vector lengths.
- (D) Right: the printed widths were 0.486, 0.5 and 1.0.

</details>

**Q78 (single).** Why is the chapter's $O(N^2\times27)$ neighbor-list construction only suitable for small systems?

- (A) It is wrong for large systems.
- (B) Cost and memory grow quadratically; production codes use cell lists for $O(N)$ cost.
- (C) It needs a GPU.
- (D) PyTorch limits tensors to 27 dimensions.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it is correct, just slow.
- (B) Right: all $N\times N\times27$ pairs are formed before filtering.
- (C) Wrong: it runs on CPU (the chapter used CPU only).
- (D) Wrong: the 27 is the number of shift vectors, not a tensor dimension limit.

</details>

**Q79 (multiple — select all that apply).** Which statements about radius graphs for molecules are correct?

- (A) Edges connect all pairs of atoms closer than the cutoff $r_c$.
- (B) They include non-bonded neighbors within the cutoff, not only chemical bonds.
- (C) They change when atoms move, so they must be rebuilt (or a skin added) during dynamics.
- (D) They are always complete graphs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: a radius graph is defined by the cutoff.
- (B) Right: the graph is geometric, not chemical.
- (C) Right: MD codes rebuild neighbor lists periodically, with a "skin" margin beyond the cutoff.
- (D) Wrong: only for very small systems or large cutoffs (the EGNN demo used a complete graph on purpose).

</details>

**Q80 (multiple — select all that apply).** In Worked Example 17.3, which design choices were made?

- (A) Mean pooling over the 4 atoms, because energy per atom is intensive.
- (B) A smooth cosine cutoff on the radial features.
- (C) Training on strained and rattled crystals, then evaluating the perfect-lattice equation of state.
- (D) Absolute atom positions as features.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: the target is energy per atom, an intensive quantity.
- (B) Right: $f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]$ multiplies the RBF features.
- (C) Right: the predicted minimum was at $a=1.57$ vs exact 1.55.
- (D) Wrong: only distances, so the model is invariant.

</details>

## Part I — Invariant models and forces (Q81–Q89)

**Q81 (single).** Why are distance-based models E(3)-invariant?

- (A) Distances do not change under translations, rotations or reflections.
- (B) Because they use float64.
- (C) Because they use cutoffs.
- (D) They are not invariant.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (A) Right: $\|\mathbf R\mathbf r+\mathbf t-(\mathbf R\mathbf r'+\mathbf t)\|=\|\mathbf r-\mathbf r'\|$ for orthogonal $\mathbf R$.
- (B) Wrong: precision only affects how tightly we can test.
- (C) Wrong: cutoffs keep the graph sparse and smooth but are not the source of invariance.
- (D) Wrong: the chapter verified invariance to printed precision.

</details>

**Q82 (multiple — select all that apply).** Forces computed as $-\partial E/\partial\mathbf r$ by autograd from a distance-based energy are...

- (A) Conservative (the gradient of a scalar energy).
- (B) Rotation-equivariant.
- (C) Summing to zero over atoms (translation invariance).
- (D) Independent of the energy model.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $\mathbf F=-\nabla E$ is curl-free, so work around closed loops vanishes.
- (B) Right: the chapter's test printed `True`.
- (C) Right: net force $3.5\times10^{-18}$.
- (D) Wrong: the forces are the gradient of that particular energy model.

</details>

**Q83 (single).** Why use `create_graph=True` when computing forces during training?

- (A) To save memory.
- (B) So the force loss can be backpropagated into the weights (a second-order derivative).
- (C) It is needed to compute forces at all.
- (D) It makes the forces symmetric.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: it costs memory.
- (B) Right: the force is itself a function of the weights, and its graph is needed for the second backward pass.
- (C) Wrong: forces can be computed without it at evaluation.
- (D) Wrong: symmetry comes from the energy's invariance, not from this flag.

</details>

**Q84 (single).** What does a hard cutoff ($f_c=1$ for $r<r_c$, 0 beyond) do to an energy model?

- (A) Nothing.
- (B) The energy jumps when an atom crosses $r_c$, giving infinite forces at that point and poor energy conservation in MD.
- (C) It improves accuracy.
- (D) It makes the model equivariant.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: a step in the energy is a delta function in the force.
- (B) Right: the chapter measured a 0.082 jump versus $1.7\times10^{-7}$ for the smooth cutoff.
- (C) Wrong: discontinuities make learning and MD worse, not better.
- (D) Wrong: equivariance comes from using distances, not from the cutoff shape.

</details>

**Q85 (multiple — select all that apply).** In the dense LJ model, distances were computed as `(diff.pow(2).sum(-1) + torch.eye(N)).sqrt()`. Which statements are true?

- (A) The gradient of $\sqrt x$ at $x=0$ is infinite.
- (B) Even masked self-pairs can produce NaN gradients via $0\times\infty$.
- (C) Adding 1 on the diagonal keeps all gradients finite.
- (D) It changes the off-diagonal distances.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: $\frac{d}{dx}\sqrt x=\frac{1}{2\sqrt x}$ diverges at 0.
- (B) Right: the most common source of NaN forces.
- (C) Right: the diagonal distance becomes 1 before the square root, and the masked self-pair contributes nothing.
- (D) Wrong: only the diagonal is modified (then masked).

</details>

**Q86 (single).** In Worked Example 17.2, what did adding force matching do?

- (A) Improved force MAE but worsened energy MAE.
- (B) Improved both: energy MAE 0.83 → 0.37 and force MAE 5.96 → 3.29.
- (C) Nothing measurable.
- (D) Made training diverge.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: both errors improved.
- (B) Right: forces give 18 extra labels per configuration that constrain the shape of the energy surface.
- (C) Wrong: the force MAE fell from 5.96 to 3.29.
- (D) Wrong: training was stable in both runs.

</details>

**Q87 (single).** What do distance-based (E(3)-invariant) models predict for a chiral molecule and its mirror image?

- (A) Different energies.
- (B) Identical outputs, because reflections preserve distances.
- (C) Opposite energies.
- (D) It depends on the random seed.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: reflections preserve all distances, so the inputs are identical.
- (B) Right: fine for isolated-molecule energies, insufficient for chiral properties; signed volumes (triple products) are needed for those.
- (C) Wrong: nothing in the model changes sign under reflection.
- (D) Wrong: the equality holds for any weights.

</details>

**Q88 (multiple — select all that apply).** Which belong to a SchNet-like continuous-filter convolution?

- (A) Expanding distances in radial basis functions.
- (B) A filter network producing per-channel weights from the RBF features.
- (C) Element-wise multiplication of the filter with transformed neighbor features.
- (D) Explicit bond angles as inputs.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: Gaussians $\exp(-\gamma(r-\mu_k)^2)$ on a grid of centers.
- (B) Right: the "continuous filter" is a small MLP of the RBF vector.
- (C) Right: $\mathbf m_{j\to i}=\mathbf W(\mathbf h_j)\odot\boldsymbol\phi(\mathrm{RBF}(r_{ij}))$.
- (D) Wrong: SchNet uses distances only (DimeNet adds angles).

</details>

**Q89 (single).** How is stress obtained by autograd in Exercise 17.11?

- (A) Differentiate the energy with respect to atomic positions only.
- (B) Apply a strain $I+\boldsymbol\varepsilon$ to both positions and cell, differentiate $E$ with respect to $\boldsymbol\varepsilon$ at zero, divide by volume.
- (C) Finite differences only.
- (D) It cannot be done with autograd.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that gives forces.
- (B) Right: the trace matched a finite difference (0.159923 both).
- (C) Wrong: finite differences were used only to check the autograd result.
- (D) Wrong: autograd differentiates with respect to the strain like any other input.

</details>

## Part J — E(3)-equivariant layers (Q90–Q95)

**Q90 (single).** What does equivariance of a position update mean?

- (A) $f(\mathbf R\mathbf x+\mathbf t)=f(\mathbf x)$
- (B) $f(\mathbf R\mathbf x+\mathbf t)=\mathbf Rf(\mathbf x)+\mathbf t$
- (C) $f(\mathbf x)=0$
- (D) $f(\mathbf R\mathbf x)=\mathbf R^{-1}f(\mathbf x)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is invariance (right for scalar features).
- (B) Right: positions rotate and translate with the input.
- (C) Wrong: that would ignore the input entirely.
- (D) Wrong: equivariance uses $\mathbf R$, not its inverse, on the output.

</details>

**Q91 (multiple — select all that apply).** Why is the EGNN coordinate update $\mathbf x_i'=\mathbf x_i+\frac{1}{N-1}\sum_j(\mathbf x_i-\mathbf x_j)\phi_x(\mathbf m_{ij})$ equivariant?

- (A) $\phi_x(\mathbf m_{ij})$ depends only on invariants (features and squared distances).
- (B) Relative vectors $\mathbf x_i-\mathbf x_j$ rotate with the system and ignore translations.
- (C) The $\mathbf x_i$ term carries the translation.
- (D) Because $\phi_x$ is a linear layer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: invariant inputs give rotation-independent weights.
- (B) Right: $(\mathbf R\mathbf x_i+\mathbf t)-(\mathbf R\mathbf x_j+\mathbf t)=\mathbf R(\mathbf x_i-\mathbf x_j)$.
- (C) Right: the update is $\mathbf x_i$ plus a rotated vector, so translating $\mathbf x_i$ translates the output.
- (D) Wrong: $\phi_x$ is an MLP; linearity is not what matters.

</details>

**Q92 (single).** A plain MLP on raw coordinates was tested for rotation equivariance. What was found?

- (A) It was exactly equivariant.
- (B) Its equivariance error was about 2.2: symmetry would have to be learned approximately from data.
- (C) It raised an error.
- (D) Its error was $10^{-10}$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: its error was about 2.2, far from zero.
- (B) Right: an unconstrained MLP has no built-in symmetry.
- (C) Wrong: it ran without errors.
- (D) Wrong: that was the EGNN.

</details>

**Q93 (multiple — select all that apply).** How does the chapter generate a uniformly random orthogonal matrix?

- (A) QR decomposition of a Gaussian matrix.
- (B) Multiplying columns of $Q$ by the signs of the diagonal of $R$.
- (C) The result may have determinant $-1$ (a reflection).
- (D) `torch.eye(3)` with noise added.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A) Right: QR of a matrix with i.i.d. Gaussian entries, after the sign fix, gives a Haar-random orthogonal matrix.
- (B) Right: this fixes the sign ambiguity of QR so the distribution is uniform (Haar).
- (C) Right: Exercise 17.12 flips a column when it needs a proper rotation.
- (D) Wrong: not orthogonal.

</details>

**Q94 (single).** In Exercise 17.12, why must predicted charges sum to zero for the dipole $\boldsymbol\mu=\sum_iq_i\mathbf r_i$?

- (A) For numerical stability.
- (B) A translation adds $(\sum_iq_i)\mathbf t$ to $\boldsymbol\mu$, so the dipole would depend on the origin.
- (C) Charges cannot be negative.
- (D) To make $\boldsymbol\mu$ rotation-invariant.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: the constraint is about origin independence, not stability.
- (B) Right: subtracting the mean charge fixed it.
- (C) Wrong: partial charges can be negative.
- (D) Wrong: the dipole should be equivariant, not invariant.

</details>

**Q95 (multiple — select all that apply).** Which are true about higher-order equivariant networks (Tensor Field Networks, NequIP, MACE)?

- (A) They carry features of higher angular momentum (vectors, rank-2 tensors, ...).
- (B) They use spherical harmonics of edge directions and tensor products.
- (C) The `e3nn` library implements their building blocks.
- (D) They distinguish polar from axial vectors through parity labels such as "1o" and "1e".
- (E) They cannot predict forces.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: features are labeled by angular momentum $\ell=0,1,2,\dots$
- (B) Right: spherical harmonics of $\hat{\mathbf r}_{ij}$ carry the directional information, tensor products combine it.
- (C) Right: `o3.Irreps`, `o3.spherical_harmonics` and tensor-product modules.
- (D) Right: polar vectors are odd ("1o"), axial vectors even ("1e") under inversion.
- (E) Wrong: they are leading force fields; forces come from autograd of the energy.

</details>

## Part K — Practical issues (Q96–Q100)

**Q96 (single).** What is over-squashing?

- (A) Node features becoming identical after many layers.
- (B) Information from exponentially many distant nodes being compressed into a fixed-size vector, making long-range sensitivities tiny.
- (C) Running out of GPU memory.
- (D) Gradients exploding.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: that is over-smoothing.
- (B) Right: Alon and Yahav (2021).
- (C) Wrong: memory exhaustion is a resource problem, not over-squashing.
- (D) Wrong: over-squashing is about vanishing *sensitivity* to distant nodes.

</details>

**Q97 (multiple — select all that apply).** In the binary-tree sensitivity experiment, which were observed?

- (A) Root-to-leaf sensitivity fell by about a factor 4 per extra level.
- (B) A virtual node raised the depth-6 sensitivity about tenfold.
- (C) A virtual node mattered most for shallow trees.
- (D) The sensitivity was computed with `torch.autograd.grad`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) Right: $1.0\times10^{-1}\to6.3\times10^{-3}\to4.0\times10^{-4}$ over two-level steps.
- (B) Right: $4.0\times10^{-4}\to4.3\times10^{-3}$.
- (C) Wrong: it barely mattered at depth 2.
- (D) Right: the gradient of the root output with respect to the input features.

</details>

**Q98 (single).** How does GraphSAGE make training on huge graphs feasible?

- (A) By using dense adjacency matrices.
- (B) By sampling a fixed number of neighbors per node per layer for a mini-batch of target nodes.
- (C) By removing all edges.
- (D) By training only the last layer.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Wrong: dense matrices are the opposite of scalable.
- (B) Right: Exercise 17.7 built an 89-node computation graph instead of the 145-node 2-hop neighborhood.
- (C) Wrong: removing all edges would remove the graph signal.
- (D) Wrong: every layer is trained; sampling limits the neighborhoods instead.

</details>

**Q99 (multiple — select all that apply).** Which are valid ways to scale or speed up GNNs?

- (A) Cluster or subgraph sampling (ClusterGCN, GraphSAINT).
- (B) Precomputing $\hat A^k\mathbf X$ and training an MLP (SGC, SIGN).
- (C) Keeping messages narrow by transforming before propagating.
- (D) Using `torch.sparse.mm` for linear aggregations.
- (E) Converting every graph to a dense $N\times N$ matrix.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) Right: training on subgraphs bounds memory per step.
- (B) Right: propagation is done once, so training is as cheap as an MLP.
- (C) Right: messages of width $f_{\text{out}}<f_{\text{in}}$ are cheaper to move.
- (D) Right: sparse matrix products implement sum aggregation directly.
- (E) Wrong: quadratic memory.

</details>

**Q100 (multiple — select all that apply).** Which statements about normalization and regularization of GNNs are correct?

- (A) DropEdge randomly removes edges in each training forward pass.
- (B) DropEdge can reduce over-smoothing.
- (C) LayerNorm is a safer default than BatchNorm when graph sizes vary widely.
- (D) DropEdge permanently deletes edges from the dataset.
- (E) In transductive node classification, test nodes are present in the graph during training, which must be reported.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) Right: a fresh random subset is dropped in every forward pass.
- (B) Right: fewer edges slow down the diffusion.
- (C) Right: BatchNorm statistics then mix very different graphs.
- (D) Wrong: edges are dropped only in a given pass.
- (E) Right: transductive results are not comparable with inductive ones unless reported.

</details>

---

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can implement, test and debug GNNs and geometric models in pure PyTorch. |
| 75–89 | Strong: review the parts behind your misses, especially scatter semantics and PBC neighbor lists. |
| 60–74 | Working knowledge: redo the worked examples and Exercises 17.2, 17.6, 17.10 and 17.13. |
| below 60 | Re-read [Chapter 17](../chapters/17-graph-neural-networks.md) and run every block yourself. |
