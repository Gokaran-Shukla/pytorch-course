# Chapter 17 — Graph neural networks

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Represent graphs as tensors (`edge_index` in COO form, node and edge features, dense and sparse adjacency) and convert between representations.
    2. Implement message passing in pure PyTorch with `index_select`, `index_add_` and `scatter_reduce`, including a numerically stable per-node (segment) softmax.
    3. Derive and implement GCN, GraphSAGE-style, GAT and GIN layers, and test permutation equivariance.
    4. Explain the expressive power of message passing through the Weisfeiler–Lehman test, and why sum aggregation is more expressive than mean or max.
    5. Batch many small graphs into one disconnected graph with a `batch` vector, write a `collate_fn`, and pool to graph-level predictions.
    6. Build geometric graphs for molecules and crystals (radius graphs, periodic boundary conditions with the minimum-image convention), and write invariant (distance-based) and E(3)-equivariant (EGNN) layers whose symmetry you verify numerically.
    7. Predict energies and, through autograd, forces of atomistic systems, and diagnose over-smoothing and over-squashing.

**Prerequisites:** [Chapter 3](03-tensors-advanced.md) (advanced indexing, gather/scatter), [Chapter 5](05-autograd-advanced.md) (gradients of outputs with respect to inputs), [Chapter 7](07-nn-module.md), [Chapter 9](09-data-pipelines.md) (custom `collate_fn`), and [Chapter 15](15-attention-transformers.md) (attention). [Chapter 28](28-ml-interatomic-potentials.md) builds full machine-learned interatomic potentials on top of the geometric layers introduced here.

Everything in this chapter is written in plain PyTorch. Libraries such as PyTorch Geometric (PyG) and DGL implement the same ideas with optimized kernels; we show their equivalents in a few non-executed blocks so you can map what you learn here onto them.

---

## 17.1 Graphs as tensors

A graph $G=(\mathcal V,\mathcal E)$ has $N=|\mathcal V|$ nodes and $E=|\mathcal E|$ directed edges $(j\to i)$. An undirected edge is stored as **two** directed edges. Learning on graphs needs three kinds of tensors:

| Tensor | Shape | Meaning |
|---|---|---|
| `x` | `(N, F)` | node features (atom type, degree, one-hot labels, ...) |
| `edge_index` | `(2, E)`, `long` | row 0 = source $j$, row 1 = target $i$ (PyG convention: messages flow from `edge_index[0]` to `edge_index[1]`) |
| `edge_attr` | `(E, F_e)` | edge features (bond type, distance, ...) |

This **COO** (coordinate) list is the natural format for message passing: memory is $O(N+E)$, not $O(N^2)$. A dense adjacency matrix $A\in\{0,1\}^{N\times N}$ with $A_{ij}=1$ if there is an edge $j\to i$ is convenient for small graphs and for checking code, and PyTorch's sparse tensors sit in between.

Useful derived quantities:

- **In-degree** $\deg(i)=\sum_jA_{ij}$, computed with `torch.bincount(edge_index[1], minlength=N)`.
- **Self-loops**: append edges $(i\to i)$ so a node's own features take part in its update.
- **Symmetrization**: concatenate `edge_index` with its row-flipped version and remove duplicates with `torch.unique(..., dim=1)`.

```python
import torch
torch.manual_seed(0)

# A small undirected graph: a triangle 0-1-2 plus a tail 2-3-4
und = torch.tensor([[0, 1, 2, 2, 3],
                    [1, 2, 0, 3, 4]])
edge_index = torch.cat([und, und.flip(0)], dim=1)          # both directions
N = 5
print("edge_index shape:", tuple(edge_index.shape), "dtype:", edge_index.dtype)

deg = torch.bincount(edge_index[1], minlength=N)
print("degrees:", deg.tolist())

A = torch.zeros(N, N)
A[edge_index[1], edge_index[0]] = 1.0                      # A[i, j] = 1 for edge j -> i
print("symmetric:", torch.equal(A, A.T), "| A.sum(1) == deg:", torch.equal(A.sum(1).long(), deg))

# back from dense to COO
rows, cols = A.nonzero(as_tuple=True)
ei_back = torch.stack([cols, rows])
print("same edge set:", set(map(tuple, ei_back.T.tolist())) == set(map(tuple, edge_index.T.tolist())))

# add self-loops and remove duplicates
loops = torch.arange(N).repeat(2, 1)
ei_sl = torch.unique(torch.cat([edge_index, loops, edge_index[:, :2]], dim=1), dim=1)
print("edges with self-loops (duplicates removed):", ei_sl.size(1))

# sparse COO tensor and sparse-dense matrix product
A_sp = torch.sparse_coo_tensor(edge_index.flip(0), torch.ones(edge_index.size(1)), (N, N)).coalesce()
x = torch.randn(N, 3)
print("sparse @ x equals dense @ x:", torch.allclose(torch.sparse.mm(A_sp, x), A @ x))
print("nnz:", A_sp._nnz(), "of", N * N, "entries")
```

**What you should see.** `edge_index` has shape `(2, 10)` (five undirected edges stored twice) and dtype `torch.int64`. Degrees are `[2, 2, 3, 2, 1]`: node 2 joins the triangle and the tail, node 4 is the end of the tail. The dense matrix is symmetric and its row sums equal the degrees; converting back to COO gives the same edge set. Adding 5 self-loops (plus two deliberately duplicated edges) and calling `torch.unique(..., dim=1)` leaves 15 edges. The sparse product agrees with the dense one, and the sparse tensor stores 10 nonzeros out of 25 entries.

Note the orientation conventions, because they are the most common source of silent GNN bugs: `edge_index[0]` is the **source** $j$, `edge_index[1]` the **target** $i$, and the dense matrix uses $A_{ij}$ for the edge $j\to i$, so that $(A\mathbf X)_i=\sum_{j\to i}\mathbf x_j$ sums incoming neighbors. For the sparse tensor we therefore pass the indices flipped, `(row=i, col=j)`. For undirected graphs all conventions agree, which is exactly why orientation bugs survive until someone uses a directed graph.

!!! warning "`edge_index` must be `long` and on the same device as `x`"
    Index tensors of dtype `int32` work in some functions and fail in others; keep them `torch.long`. When moving a graph to the GPU, move `edge_index` too: indexing a CUDA tensor with a CPU index tensor raises a device-mismatch error.

---

## 17.2 Message passing with gather and scatter

Almost every GNN layer is an instance of the **message-passing** scheme (Gilmer et al., 2017):

$$
\mathbf m_{j\to i} = \phi\big(\mathbf h_i,\mathbf h_j,\mathbf e_{ji}\big),\qquad
\mathbf a_i = \bigoplus_{j\in\mathcal N(i)} \mathbf m_{j\to i},\qquad
\mathbf h_i' = \gamma\big(\mathbf h_i,\mathbf a_i\big),
$$

where $\phi$ is a message function, $\bigoplus$ a **permutation-invariant** aggregation (sum, mean, max, attention-weighted sum) and $\gamma$ an update function. In tensors, with `src, dst = edge_index`:

1. **Gather**: `x[src]` (or `x.index_select(0, src)`) gives an `(E, F)` tensor of source features, one row per edge; likewise `x[dst]`.
2. **Message**: apply $\phi$ row-wise to get `msg` of shape `(E, F')`.
3. **Scatter**: reduce the rows of `msg` into their target nodes: `out.index_add_(0, dst, msg)` for sums, or `out.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(msg), msg, reduce="amax", include_self=False)` for max/mean/min/prod.

Gather and scatter are each other's adjoints: the backward of `index_select` is `index_add_` and vice versa, which is why autograd handles GNNs without any special code.

**Permutation equivariance.** Relabeling nodes by a permutation $P$ (rows of `x` permuted, indices in `edge_index` relabeled) must permute the output in the same way: $f(P\mathbf X, PAP^\top)=Pf(\mathbf X,A)$. Message passing guarantees this because aggregation does not depend on the order of neighbors. Testing it numerically catches bugs such as accidentally using node indices as features.

```python
import torch
torch.manual_seed(0)

def scatter(src, index, dim_size, reduce="sum"):
    """Reduce rows of src (E, F) into dim_size buckets given by index (E,)."""
    out = torch.zeros(dim_size, src.size(1), dtype=src.dtype)
    if reduce == "sum":
        return out.index_add_(0, index, src)
    if reduce == "mean":
        out.index_add_(0, index, src)
        cnt = torch.bincount(index, minlength=dim_size).clamp_min(1).unsqueeze(1)
        return out / cnt
    if reduce in ("amax", "amin"):
        idx = index.unsqueeze(1).expand_as(src)
        return out.scatter_reduce_(0, idx, src, reduce=reduce, include_self=False)
    raise ValueError(reduce)

und = torch.tensor([[0, 1, 2, 2, 3], [1, 2, 0, 3, 4]])
edge_index = torch.cat([und, und.flip(0)], dim=1)
N = 5
src, dst = edge_index
x = torch.arange(N * 2, dtype=torch.float).view(N, 2)       # easy-to-read features
A = torch.zeros(N, N); A[dst, src] = 1.0

msg = x[src]                                               # gather: (E, 2)
print("sum  :", scatter(msg, dst, N, "sum").tolist())
print("dense A @ x:", (A @ x).tolist())
print("mean :", scatter(msg, dst, N, "mean").tolist())
print("max  :", scatter(msg, dst, N, "amax").tolist())

# isolated node: what do the reductions give?
x6 = torch.cat([x, torch.tensor([[100.0, 100.0]])])        # node 5 has no edges
print("isolated node, sum/mean/max:", scatter(x6[src], dst, 6, "sum")[5].tolist(),
      scatter(x6[src], dst, 6, "mean")[5].tolist(), scatter(x6[src], dst, 6, "amax")[5].tolist())

# permutation equivariance of one message-passing layer
W_self, W_nbr = torch.randn(2, 4), torch.randn(2, 4)
def layer(x, edge_index):
    s, d = edge_index
    return torch.relu(x @ W_self + scatter(x[s] @ W_nbr, d, x.size(0), "sum"))
perm = torch.randperm(N)
inv = torch.empty_like(perm); inv[perm] = torch.arange(N)   # old label -> new label
out = layer(x, edge_index)
out_p = layer(x[perm], inv[edge_index])
print("equivariant:", torch.allclose(out_p, out[perm]))
```

**What you should see.** The scatter-sum equals the dense product `A @ x` row for row (for example node 3 receives $x_2+x_4=[4,5]+[8,9]=[12,14]$). Mean divides by the in-degree: node 2 averages its three neighbors to $[2.667, 3.667]$. Max takes the element-wise maximum over neighbors: node 3 gets $[8,9]$. The isolated node 5 gets $[0,0]$ for all three reductions, even though its own feature is 100. The relabeled layer passes the equivariance test (`True`).

The relabeling step is worth spelling out. `x[perm]` puts old node `perm[k]` in new row `k`. An edge between old nodes $j\to i$ must become an edge between their *new* labels, `inv[j] -> inv[i]`, where `inv` is the inverse permutation; indexing `inv[edge_index]` applies it to all edges at once. If you instead wrote `perm[edge_index]`, the test would fail even for a correct layer.

!!! warning "Empty neighborhoods and `scatter_reduce`"
    With `include_self=False`, a node with no incoming edges keeps the initial value of `out` (here zeros), not $-\infty$. That is usually what you want for max-aggregation, but be aware of it: it means "no neighbors" and "all neighbors have value 0" look identical. Mean aggregation needs the degree clamped to at least 1 to avoid division by zero.

!!! warning "Determinism on GPUs"
    `index_add_` and `scatter_reduce_` on CUDA use atomic additions, whose order varies between runs, so float results can differ in the last bits from run to run. With `torch.use_deterministic_algorithms(True)` PyTorch uses deterministic implementations where available and raises an error otherwise. On CPU these operations are deterministic.

### A reusable message-passing base class

PyG's `MessagePassing` class factors every layer into `message`, `aggregate` and `update`. A minimal version in plain PyTorch makes the following layers short:

```python
import torch, torch.nn as nn
torch.manual_seed(0)

class MessagePassing(nn.Module):
    def __init__(self, aggr="sum"):
        super().__init__()
        self.aggr = aggr

    def propagate(self, edge_index, x, **kwargs):
        src, dst = edge_index
        msg = self.message(x[src], x[dst], **kwargs)          # (E, F')
        out = torch.zeros(x.size(0), msg.size(1), dtype=msg.dtype)
        if self.aggr == "max":
            idx = dst.unsqueeze(1).expand_as(msg)
            agg = out.scatter_reduce(0, idx, msg, reduce="amax", include_self=False)
        else:
            agg = out.index_add(0, dst, msg)
            if self.aggr == "mean":
                agg = agg / torch.bincount(dst, minlength=x.size(0)).clamp_min(1).unsqueeze(1)
        return self.update(agg, x)

    def message(self, x_j, x_i, **kwargs):
        return x_j

    def update(self, agg, x):
        return agg

class SAGELayer(MessagePassing):
    """GraphSAGE-style layer: h_i' = W1 h_i + W2 AGG_j h_j."""
    def __init__(self, f_in, f_out, aggr="mean"):
        super().__init__(aggr)
        self.lin_self, self.lin_nbr = nn.Linear(f_in, f_out), nn.Linear(f_in, f_out, bias=False)
    def forward(self, x, edge_index):
        return self.propagate(edge_index, x)
    def update(self, agg, x):
        return self.lin_self(x) + self.lin_nbr(agg)

und = torch.tensor([[0, 1, 2, 2, 3], [1, 2, 0, 3, 4]])
edge_index = torch.cat([und, und.flip(0)], dim=1)
x = torch.randn(5, 8)
for aggr in ["sum", "mean", "max"]:
    torch.manual_seed(1)                                   # identical weights for all three
    layer = SAGELayer(8, 4, aggr)
    out = layer(x, edge_index)
    out.sum().backward()
    print(f"{aggr:4s}: out {tuple(out.shape)}, grad {tuple(layer.lin_nbr.weight.grad.shape)}, "
          f"node 4 (1 neighbor) {out[4, 0].item():+.4f}, node 2 (3 neighbors) {out[2, 0].item():+.4f}")
```

**What you should see.** Each variant outputs a `(5, 4)` tensor and the neighbor weight matrix receives a `(4, 8)` gradient. Because we reseed before building each layer, the three layers have identical weights, so the differences come only from the aggregator. Node 4 has a single neighbor, and sum, mean and max of one vector are the same vector: all three print +1.3614. Node 2 has three neighbors and the aggregators disagree: +0.6630 (sum), +0.3367 (mean), +0.7593 (max).

The same `propagate` machinery, with different `message`/`update` methods, gives every layer in this chapter. Gradients flow through the gather and scatter automatically; even the `amax` reduction is differentiable (the gradient goes to the arg-max element, split evenly between ties).

```python
# no-check
# The PyG equivalent (not installed in the course environment)
from torch_geometric.nn import MessagePassing, SAGEConv
from torch_geometric.utils import scatter, add_self_loops, degree, to_undirected
conv = SAGEConv(8, 4, aggr="mean")      # same math as SAGELayer above
out = conv(x, edge_index)
```

---
## 17.3 Graph convolutional networks (GCN)

**From spectra to a simple rule.** On a graph, the analogue of the Fourier basis is the eigenbasis of the normalized Laplacian $L=I-D^{-1/2}AD^{-1/2}=U\Lambda U^\top$. A "spectral convolution" multiplies the graph Fourier coefficients $U^\top\mathbf x$ by a filter $g(\Lambda)$: $g\star\mathbf x=Ug(\Lambda)U^\top\mathbf x$. Computing $U$ costs $O(N^3)$, so Defferrard et al. (2016) approximated $g$ by a polynomial in $L$, which needs only sparse matrix products, and is **localized**: a degree-$K$ polynomial mixes information from $K$-hop neighborhoods. Kipf and Welling (2017) kept only the first-order term, tied its two coefficients, and applied a **renormalization trick** (add self-loops before normalizing) to keep the operator's spectrum in $[-1,1]$ and prevent exploding or vanishing activations when layers are stacked:

$$
\mathbf H^{(\ell+1)}=\sigma\!\left(\hat D^{-1/2}\hat A\hat D^{-1/2}\,\mathbf H^{(\ell)}\mathbf W^{(\ell)}\right),\qquad \hat A=A+I,\quad \hat D_{ii}=\sum_j\hat A_{ij}.
$$

Per node this reads $\mathbf h_i'=\sigma\big(\sum_{j\in\mathcal N(i)\cup\{i\}}\frac{1}{\sqrt{\hat d_i\hat d_j}}\mathbf W^\top\mathbf h_j\big)$: a message-passing layer whose message is the transformed neighbor feature scaled by the **symmetric normalization** $1/\sqrt{\hat d_i\hat d_j}$. High-degree neighbors are down-weighted; the self-loop keeps the node's own feature.

**Node classification.** The standard semi-supervised task: one graph, labels on a few nodes, predict the rest. Training uses the full graph in every forward pass but computes the loss only on the training mask. We test on a **stochastic block model** (SBM): nodes belong to communities, edges are dense inside communities and sparse between them, and node features carry only a weak, noisy hint of the class. A plain MLP sees only each node's own noisy feature; a GCN averages over neighbors, who mostly share the class, and denoises.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# --- a 3-community stochastic block model ---
N, C = 300, 3
y = torch.arange(N) % C
p_in, p_out = 0.06, 0.004
P = torch.where(y[:, None] == y[None, :], p_in, p_out)
upper = torch.triu(torch.rand(N, N) < P, diagonal=1)
A = (upper | upper.T).float()
edge_index = A.nonzero().T.flip(0)                         # (2, E): row 0 = source j
x = F.one_hot(y, C).float() * 0.5 + torch.randn(N, 16).narrow(1, 0, C) * 1.0
x = torch.cat([x, torch.randn(N, 13)], dim=1)              # 3 weakly informative + 13 noise features
perm = torch.randperm(N)
train_mask = torch.zeros(N, dtype=torch.bool); train_mask[perm[:30]] = True
val_mask = torch.zeros(N, dtype=torch.bool); val_mask[perm[30:100]] = True
test_mask = torch.zeros(N, dtype=torch.bool); test_mask[perm[100:]] = True
print(f"nodes {N}, edges {edge_index.size(1)}, mean degree {edge_index.size(1) / N:.2f}, "
      f"intra-community edge fraction {(y[edge_index[0]] == y[edge_index[1]]).float().mean():.3f}")

def gcn_norm(edge_index, N):
    loops = torch.arange(N).repeat(2, 1)
    ei = torch.cat([edge_index, loops], dim=1)
    deg = torch.bincount(ei[1], minlength=N).float()
    w = deg[ei[0]].rsqrt() * deg[ei[1]].rsqrt()               # 1/sqrt(d_j d_i) per edge
    return ei, w

class GCNLayer(nn.Module):
    def __init__(self, f_in, f_out):
        super().__init__()
        self.lin = nn.Linear(f_in, f_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(f_out))
    def forward(self, x, ei, w):
        h = self.lin(x)                                       # transform first: cheaper if f_out < f_in
        out = torch.zeros_like(h).index_add_(0, ei[1], h[ei[0]] * w.unsqueeze(1))
        return out + self.bias

class GCN(nn.Module):
    def __init__(self, f_in, hidden, f_out, p=0.5):
        super().__init__()
        self.l1, self.l2, self.p = GCNLayer(f_in, hidden), GCNLayer(hidden, f_out), p
    def forward(self, x, ei, w):
        h = F.dropout(F.relu(self.l1(x, ei, w)), self.p, self.training)
        return self.l2(h, ei, w)

ei, w = gcn_norm(edge_index, N)
# check against the dense formula
A_hat = A + torch.eye(N); d = A_hat.sum(1)
A_norm = A_hat / torch.sqrt(d[:, None] * d[None, :])
layer = GCNLayer(16, 4)
print("sparse GCN == dense GCN:", torch.allclose(layer(x, ei, w), A_norm @ layer.lin(x) + layer.bias, atol=1e-6))

def train(model, use_graph):
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_val, best_test = 0, 0
    for epoch in range(200):
        model.train()
        out = model(x, ei, w) if use_graph else model(x)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = (model(x, ei, w) if use_graph else model(x)).argmax(1)
        val = (pred[val_mask] == y[val_mask]).float().mean().item()
        if val > best_val:                                     # model selection on validation
            best_val, best_test = val, (pred[test_mask] == y[test_mask]).float().mean().item()
    return best_val, best_test

torch.manual_seed(1)
mlp = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, C))
print("MLP: val %.3f, test %.3f" % train(mlp, use_graph=False))
torch.manual_seed(1)
print("GCN: val %.3f, test %.3f" % train(GCN(16, 32, C), use_graph=True))
```

**What you should see.** The graph has 300 nodes and 1,926 directed edges (mean degree 6.42), and 87.5% of edges connect nodes of the same community. The scatter-based GCN layer matches the dense formula $\hat D^{-1/2}\hat A\hat D^{-1/2}XW+b$. With only 30 labeled nodes, the MLP reaches a validation accuracy of 0.314 and test accuracy 0.350, close to chance (1/3), because each node's own features are too noisy. The GCN reaches 0.929 on validation and **0.855** on the test nodes.

The GCN uses exactly the same 30 labels as the MLP; its advantage comes from **homophily** (edges connect similar nodes), which makes neighborhood averaging a denoiser. On **heterophilous** graphs (edges mostly between different classes, such as bipartite interaction graphs) plain GCN can be *worse* than an MLP; remedies include separate self and neighbor weights (GraphSAGE-style, 17.2), concatenating representations from different hops, or signed/attention-based aggregation.

!!! tip "Transform, then propagate"
    `GCNLayer` applies the linear map before the scatter. Since $\hat A_{\text{norm}}(\mathbf X\mathbf W)=(\hat A_{\text{norm}}\mathbf X)\mathbf W$, the order does not change the result, but messages of width $f_{\text{out}}$ are cheaper to move than width $f_{\text{in}}$ when $f_{\text{out}}<f_{\text{in}}$. Also, the normalization weights depend only on the graph: compute them once and reuse them (PyG calls this `cached=True`).

### Over-smoothing

Repeatedly applying $\hat A_{\text{norm}}$ is a **diffusion** (a lazy random walk with symmetric normalization). Its largest eigenvalue is 1 with eigenvector $\propto\sqrt{\hat d_i}$; all other eigenvalues have magnitude $<1$ on a connected non-bipartite graph. Therefore $\hat A_{\text{norm}}^K\mathbf X$ converges, as $K\to\infty$, to a rank-one matrix in which every node's feature vector is proportional to $\sqrt{\hat d_i}$ times a common vector: all node-specific information is erased. Deep GCNs suffer from this **over-smoothing**. We can watch it happen with the **Dirichlet energy** $E(\mathbf X)=\tfrac12\sum_{(i,j)}\big\|\mathbf x_i/\sqrt{\hat d_i}-\mathbf x_j/\sqrt{\hat d_j}\big\|^2$, which measures how much features vary across edges after removing the trivial $\sqrt{\hat d}$ profile.

```python
import torch
torch.manual_seed(0)
N, C = 300, 3
y = torch.arange(N) % C
P = torch.where(y[:, None] == y[None, :], 0.06, 0.004)
upper = torch.triu(torch.rand(N, N) < P, diagonal=1)
A = (upper | upper.T).float()
A_hat = A + torch.eye(N); d = A_hat.sum(1)
A_norm = A_hat / torch.sqrt(d[:, None] * d[None, :])
src, dst = A.nonzero().T

def dirichlet(X):
    Z = X / d.sqrt().unsqueeze(1)
    return 0.5 * ((Z[src] - Z[dst]) ** 2).sum().item()

def class_separation(X):
    Z = X / d.sqrt().unsqueeze(1)                     # remove the trivial sqrt(degree) profile
    means = torch.stack([Z[y == c].mean(0) for c in range(C)])
    within = torch.stack([Z[y == c].var(0).sum() for c in range(C)]).mean()
    return ((means - means.mean(0)) ** 2).sum().item() / within.item()

X = torch.randn(N, 8) + 2.0 * torch.nn.functional.one_hot(y, C).float().repeat(1, 3)[:, :8]
evals = torch.linalg.eigvalsh(A_norm)
print("isolated nodes:", int((A.sum(1) == 0).sum()), "| six largest eigenvalues of A_norm:",
      [round(v, 4) for v in evals[-6:].flip(0).tolist()])
for K in [0, 1, 2, 4, 8, 16, 64, 256]:
    XK = torch.linalg.matrix_power(A_norm, K) @ X
    print(f"K={K:3d}: Dirichlet energy {dirichlet(XK):10.4f}   class separation {class_separation(XK):8.3f}")
```

**What you should see.** The graph has 2 isolated nodes, and the six largest eigenvalues are 1.0, 1.0, 1.0, 0.8978, 0.8857 and 0.7899. The Dirichlet energy falls monotonically, from 2,388 to 388 after one step and to essentially 0 after 64. The class separation (between-class over within-class variance of the degree-normalized features) first **rises** from 2.41 to a maximum of 10.17 at $K=2$, then falls to 4.27 at $K=8$, 0.83 at $K=16$ and 0.016 at $K=64$.

This is the clearest picture of what message passing does: a few rounds of smoothing *help* (the classes separate because noise averages out inside communities), many rounds *hurt* (communities merge into one global average). The eigenvalues explain the rates. Eigenvalue 1 appears once per connected component: here once for the giant component and once for each of the two isolated nodes (a node with only its self-loop is never mixed with anything). The next two, about 0.898 and 0.886, belong to the community structure: these modes decay like $0.9^K$, still 0.18 of their size at $K=16$ but only $10^{-3}$ at $K=64$, which is exactly when the class separation collapses. Remedies used in practice: few layers (2–4 is typical for node classification), residual or "initial residual" connections (GCNII), jumping-knowledge concatenation of all layers, normalization layers designed for graphs (PairNorm), and decoupling depth of propagation from depth of transformation (APPNP: propagate personalized PageRank with a restart probability).

---

## 17.4 Graph attention networks (GAT)

GCN fixes the neighbor weights by degree. **Graph attention** (Veličković et al., 2018) learns them:

$$
e_{ij}=\mathrm{LeakyReLU}\big(\mathbf a^\top[\mathbf W\mathbf h_i\,\|\,\mathbf W\mathbf h_j]\big),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal N(i)}\exp(e_{ik})},\qquad
\mathbf h_i'=\sigma\Big(\sum_{j\in\mathcal N(i)}\alpha_{ij}\mathbf W\mathbf h_j\Big).
$$

This is attention (Chapter 15) restricted to the graph's edges: each node attends only to its neighbors. With $K$ heads, outputs are concatenated in hidden layers and averaged in the last layer.

Implementation details:

- Split $\mathbf a=[\mathbf a_{\text{dst}};\mathbf a_{\text{src}}]$, so $e_{ij}=\mathrm{LeakyReLU}(\mathbf a_{\text{dst}}^\top\mathbf W\mathbf h_i+\mathbf a_{\text{src}}^\top\mathbf W\mathbf h_j)$: compute one scalar per node per head, then gather per edge. No $(E, 2F)$ concatenation is needed.
- The softmax is over a variable number of edges per target node: a **segment softmax**. For numerical stability subtract the per-node maximum, computed with `scatter_reduce(..., "amax")`, before exponentiating; then sum with `index_add_` and divide.
- **GATv2** (Brody et al., 2022) applies the nonlinearity *before* the dot product, $e_{ij}=\mathbf a^\top\mathrm{LeakyReLU}(\mathbf W[\mathbf h_i\|\mathbf h_j])$. The original form is "static": the ranking of neighbors by $e_{ij}$ is the same for every query node $i$ (because $\mathbf a_{\text{dst}}^\top\mathbf W\mathbf h_i$ is a shared shift and LeakyReLU is monotone); GATv2 makes attention truly dynamic.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def segment_softmax(scores, index, N):
    """Softmax of scores (E, H) over edges grouped by index (E,)."""
    H = scores.size(1)
    idx = index.unsqueeze(1).expand(-1, H)
    smax = torch.full((N, H), float("-inf")).scatter_reduce(0, idx, scores, "amax", include_self=True)
    ex = (scores - smax[index]).exp()
    denom = torch.zeros(N, H).index_add_(0, index, ex)
    return ex / denom[index]

class GATLayer(nn.Module):
    def __init__(self, f_in, f_out, heads=2, concat=True):
        super().__init__()
        self.H, self.F, self.concat = heads, f_out, concat
        self.lin = nn.Linear(f_in, heads * f_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, f_out) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, f_out) * 0.1)
    def forward(self, x, edge_index, return_alpha=False):
        N = x.size(0)
        loops = torch.arange(N).repeat(2, 1)
        src, dst = torch.cat([edge_index, loops], dim=1)        # attend to self too
        h = self.lin(x).view(N, self.H, self.F)                  # (N, H, F)
        s_src = (h * self.a_src).sum(-1)                         # (N, H) one scalar per node per head
        s_dst = (h * self.a_dst).sum(-1)
        e = F.leaky_relu(s_src[src] + s_dst[dst], 0.2)           # (E, H)
        alpha = segment_softmax(e, dst, N)                       # (E, H)
        out = torch.zeros(N, self.H, self.F).index_add_(0, dst, alpha.unsqueeze(-1) * h[src])
        out = out.reshape(N, -1) if self.concat else out.mean(1)
        return (out, alpha, dst) if return_alpha else out

und = torch.tensor([[0, 1, 2, 2, 3], [1, 2, 0, 3, 4]])
edge_index = torch.cat([und, und.flip(0)], dim=1)
x = torch.randn(5, 6)
gat = GATLayer(6, 4, heads=2)
out, alpha, dst = gat(x, edge_index, return_alpha=True)
print("output:", tuple(out.shape), "| alpha:", tuple(alpha.shape))
print("attention sums per node and head:", torch.zeros(5, 2).index_add_(0, dst, alpha).tolist())

# compare with a dense masked softmax
N = 5
A = torch.eye(N, dtype=torch.bool); A[edge_index[1], edge_index[0]] = True
h = gat.lin(x).view(N, 2, 4)
s_src, s_dst = (h * gat.a_src).sum(-1), (h * gat.a_dst).sum(-1)
E = F.leaky_relu(s_dst.T[:, :, None] + s_src.T[:, None, :], 0.2)   # (H, N_dst, N_src)
att = E.masked_fill(~A, float("-inf")).softmax(-1)
dense_out = (att @ h.transpose(0, 1)).transpose(0, 1).reshape(N, -1)
print("segment softmax == dense masked softmax:", torch.allclose(out, dense_out, atol=1e-6))

# stability: huge scores do not overflow thanks to the max subtraction
big = torch.tensor([[1000.0], [1001.0], [5.0]]); grp = torch.tensor([0, 0, 1])
print("stable segment softmax:", segment_softmax(big, grp, 2).flatten().tolist())
```

**What you should see.** The layer maps 5 nodes to 8 features (2 heads × 4, concatenated) and computes 15 attention weights per head (10 edges plus 5 self-loops). The attention weights into every node sum to 1 for each head (one value prints as 0.99999994, float32 round-off). The segment softmax matches a dense masked softmax over the adjacency matrix. Scores of 1000 and 1001 give probabilities 0.2689 and 0.7311 without overflow, and a single edge in its own group gets weight 1.0.

!!! warning "Attention is not explanation"
    It is tempting to read $\alpha_{ij}$ as "how important neighbor $j$ is". Attention weights are one factor of many (values, multiple heads, later layers) and can be changed substantially without changing predictions. Use them as a diagnostic, not as an attribution method; gradient-based or perturbation-based attributions are more faithful.

---

## 17.5 Expressive power: Weisfeiler–Lehman and GIN

What can message passing *not* do? The answer comes from a classical graph-isomorphism heuristic, the **1-dimensional Weisfeiler–Lehman (1-WL) test**, also called color refinement:

1. Give every node the same color (or a color from its label).
2. Repeat: each node's new color is a hash of (its color, the **multiset** of its neighbors' colors). When comparing two graphs, refine them **jointly** (as one disjoint union) so that the same color number means the same thing in both; comparing palettes built separately for each graph is a classic implementation bug.
3. Two graphs whose color histograms ever differ are certainly non-isomorphic; if the histograms stabilize identically, 1-WL cannot tell them apart.

Xu et al. (2019) and Morris et al. (2019) proved that **any message-passing GNN is at most as powerful as 1-WL** at distinguishing graphs: if 1-WL assigns two nodes the same color after $k$ rounds, any $k$-layer MPNN gives them the same embedding. A GNN reaches the 1-WL bound if its aggregation is **injective on multisets** and the update is injective. This explains the aggregator hierarchy:

- **Mean** cannot distinguish multisets with the same proportions: $\{a,b\}$ vs $\{a,a,b,b\}$.
- **Max** cannot distinguish multisets with the same set of distinct elements: $\{a,b\}$ vs $\{a,a,b\}$.
- **Sum** (followed by an MLP) can distinguish all of these; with a suitable feature encoding sum is injective on bounded multisets.

The **Graph Isomorphism Network** (GIN) uses sum aggregation and an MLP update:

$$
\mathbf h_i'=\mathrm{MLP}\Big((1+\epsilon)\,\mathbf h_i+\sum_{j\in\mathcal N(i)}\mathbf h_j\Big),
$$

with $\epsilon$ a fixed or learnable scalar that lets the node distinguish its own feature from its neighbors'. GIN is as powerful as 1-WL. But 1-WL itself is limited: it cannot distinguish any two $d$-regular graphs with the same number of nodes, cannot count triangles in general, and so on. Going beyond needs higher-order GNNs, subgraph methods, positional encodings (Laplacian eigenvectors, random-walk features), or, for molecules, geometry (17.8–17.10).

```python
import torch
torch.manual_seed(0)

def wl_histograms(graphs, rounds=3):
    """1-WL color refinement run jointly on several graphs, so colors are comparable.
    graphs: list of (edge_index, N). Returns the sorted color list of each graph."""
    sizes = [n for _, n in graphs]
    offsets = [sum(sizes[:k]) for k in range(len(graphs))]
    total = sum(sizes)
    nbrs = [[] for _ in range(total)]
    for (ei, _), o in zip(graphs, offsets):
        for j, i in ei.T.tolist():
            nbrs[i + o].append(j + o)
    colors = [0] * total
    for _ in range(rounds):
        sigs = [(colors[i], tuple(sorted(colors[j] for j in nbrs[i]))) for i in range(total)]
        palette = {s: k for k, s in enumerate(sorted(set(sigs)))}   # one palette for all graphs
        colors = [palette[s] for s in sigs]
    return [sorted(colors[o:o + n]) for o, n in zip(offsets, sizes)]

def cycle(n, offset=0):
    a = torch.arange(n) + offset
    und = torch.stack([a, (torch.arange(n) + 1) % n + offset])
    return torch.cat([und, und.flip(0)], 1)

hexagon = cycle(6)                                         # one 6-cycle
two_triangles = torch.cat([cycle(3), cycle(3, offset=3)], 1)
c1, c2 = wl_histograms([(hexagon, 6), (two_triangles, 6)])
print("1-WL colors, hexagon:", c1, "| two triangles:", c2, "| distinguished:", c1 != c2)

star = torch.tensor([[1, 2, 3], [0, 0, 0]]); star = torch.cat([star, star.flip(0)], 1)
path = torch.tensor([[0, 1, 2], [1, 2, 3]]); path = torch.cat([path, path.flip(0)], 1)
c3, c4 = wl_histograms([(star, 4), (path, 4)])
print("star vs path:", c3, c4, "| distinguished:", c3 != c4)

# aggregators on multisets of neighbor features
a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
for name, m1, m2 in [("{a,b} vs {a,a,b,b}", [a, b], [a, a, b, b]),
                     ("{a,b} vs {a,a,b}", [a, b], [a, a, b])]:
    S1, S2 = torch.stack(m1), torch.stack(m2)
    print(f"{name:20s} sum differs: {not torch.equal(S1.sum(0), S2.sum(0))}, "
          f"mean differs: {not torch.equal(S1.mean(0), S2.mean(0))}, "
          f"max differs: {not torch.equal(S1.amax(0), S2.amax(0))}")

# A GIN layer gives the hexagon and two triangles identical graph embeddings
class GINLayer(torch.nn.Module):
    def __init__(self, f_in, f_out, eps=0.0):
        super().__init__()
        self.eps = eps
        self.mlp = torch.nn.Sequential(torch.nn.Linear(f_in, f_out), torch.nn.ReLU(), torch.nn.Linear(f_out, f_out))
    def forward(self, x, edge_index):
        agg = torch.zeros_like(x).index_add_(0, edge_index[1], x[edge_index[0]])
        return self.mlp((1 + self.eps) * x + agg)

gin1, gin2 = GINLayer(1, 16), GINLayer(16, 16)
def embed(ei):
    h = torch.ones(6, 1)
    h = gin2(torch.relu(gin1(h, ei)), ei)
    return h.sum(0)                                         # sum pooling
print("GIN graph embeddings equal:", torch.allclose(embed(hexagon), embed(two_triangles)))
```

**What you should see.** 1-WL gives every node of both graphs the same color, `[0, 0, 0, 0, 0, 0]`, so it cannot tell a hexagon from two triangles (`distinguished: False`), while a star and a path on four nodes are distinguished at once by their degree multisets. On the multisets, sum distinguishes both pairs; mean fails on $\{a,b\}$ vs $\{a,a,b,b\}$ (same proportions) but succeeds on $\{a,b\}$ vs $\{a,a,b\}$; max fails on both (same distinct elements). Finally, the two-layer GIN gives the hexagon and the two triangles exactly the same graph embedding.

Both graphs are 2-regular on six nodes, so every node sees "two neighbors of my color" at every round: 1-WL and therefore *every* message-passing GNN (here, a random GIN) is blind to the difference between one hexagon and two triangles, even though one is connected and the other is not, and one contains triangles. For chemistry this matters: cyclohexane and two cyclopropanes have the same "bond graph degree statistics". Geometric information (distances and angles) breaks such symmetries in practice, which is one reason 3D-aware GNNs dominate molecular property prediction.

---
## 17.6 Batching many graphs

Graph-level tasks (molecular properties, crystal energies, graph classification) involve thousands of small graphs of different sizes. Padding them to a common size wastes memory and requires masks everywhere. The standard trick is simpler: **a batch of graphs is one big disconnected graph**.

1. Concatenate node features: `x = cat([x_1, ..., x_B])`, shape $(\sum_g N_g, F)$.
2. Concatenate edge lists after **offsetting** each graph's indices by the number of nodes before it: graph $g$'s `edge_index + sum_{h<g} N_h`.
3. Record which graph each node belongs to in a `batch` vector: `batch = repeat_interleave(arange(B), sizes)`.

The adjacency matrix of the batch is block-diagonal, so message passing never mixes graphs. Graph-level readout (**pooling**) then reduces node embeddings per graph with the same scatter operations, indexed by `batch`: sum, mean or max pooling, or attention-weighted pooling.

**Choosing the pooling.** Sum pooling gives **extensive** outputs (proportional to size, like total energy); mean pooling gives **intensive** outputs (like energy per atom or a concentration) and cannot see the graph size; max pooling detects the presence of a motif. Match the pooling to the physics of the target.

```python
import torch
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(0)

class RandomGraphs(Dataset):
    """Random trees with a few extra edges; node features = one-hot atom type."""
    def __init__(self, n_graphs, n_types=3):
        self.graphs = []
        for _ in range(n_graphs):
            n = int(torch.randint(4, 9, (1,)))
            parents = [int(torch.randint(0, i, (1,))) for i in range(1, n)]
            und = torch.tensor([list(range(1, n)), parents])
            ei = torch.cat([und, und.flip(0)], 1)
            types = torch.randint(n_types, (n,))
            self.graphs.append({"x": torch.nn.functional.one_hot(types, n_types).float(),
                                "edge_index": ei, "y": torch.tensor([float(n)])})
    def __len__(self):
        return len(self.graphs)
    def __getitem__(self, i):
        return self.graphs[i]

def collate_graphs(items):
    sizes = torch.tensor([g["x"].size(0) for g in items])
    offsets = torch.cumsum(sizes, 0) - sizes                    # nodes before each graph
    x = torch.cat([g["x"] for g in items])
    edge_index = torch.cat([g["edge_index"] + o for g, o in zip(items, offsets)], dim=1)
    batch = torch.repeat_interleave(torch.arange(len(items)), sizes)
    y = torch.cat([g["y"] for g in items])
    return {"x": x, "edge_index": edge_index, "batch": batch, "y": y, "num_graphs": len(items)}

ds = RandomGraphs(10)
loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_graphs)
b = next(iter(loader))
print("sizes:", [g["x"].size(0) for g in ds.graphs[:4]])
print("x:", tuple(b["x"].shape), "| edge_index:", tuple(b["edge_index"].shape), "| batch:", b["batch"].tolist())

# no edge crosses graphs: source and target always belong to the same graph
src, dst = b["edge_index"]
print("edges stay inside their graph:", torch.equal(b["batch"][src], b["batch"][dst]))

# pooling with scatter
h = torch.ones(b["x"].size(0), 2)
B = b["num_graphs"]
sum_pool = torch.zeros(B, 2).index_add_(0, b["batch"], h)
counts = torch.bincount(b["batch"], minlength=B).unsqueeze(1)
mean_pool = sum_pool / counts
max_pool = torch.full((B, 2), float("-inf")).scatter_reduce(
    0, b["batch"].unsqueeze(1).expand_as(h), h, "amax", include_self=True)
print("sum pool:", sum_pool[:, 0].tolist(), "| mean pool:", mean_pool[:, 0].tolist(),
      "| max pool:", max_pool[:, 0].tolist())
```

**What you should see.** The first four graphs have 8, 5, 8 and 5 nodes, so the batch has 26 nodes with 3 features, 44 directed edges, and the batch vector `[0]*8 + [1]*5 + [2]*8 + [3]*5`. Every edge stays inside its graph. Pooling a constant feature of 1 gives the graph sizes `[8, 5, 8, 5]` with sum pooling and `[1, 1, 1, 1]` with mean and max pooling: only the sum "knows" how big each graph is.

!!! warning "Forgetting the offset"
    Concatenating edge lists *without* adding offsets is a classic bug: every graph's edges then point into the first graph's nodes, and the model trains without errors on nonsense. The one-line assertion `batch[src] == batch[dst]` catches it, and is worth keeping in your collate function during development.

```python
# no-check
# PyG equivalent: Data objects and a DataLoader that does exactly this collation
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool
data_list = [Data(x=g["x"], edge_index=g["edge_index"], y=g["y"]) for g in ds.graphs]
batch = next(iter(DataLoader(data_list, batch_size=4)))
print(batch.batch, global_add_pool(batch.x, batch.batch))
```

---

## 17.7 Edge features and graph-level regression

In molecules, edges carry information (single, double, aromatic bonds; distances). The **message-passing neural network** (MPNN) of Gilmer et al. (2017) makes the message depend on edge features, $\mathbf m_{j\to i}=\phi(\mathbf h_i,\mathbf h_j,\mathbf e_{ji})$, for example an MLP on the concatenation $[\mathbf h_i\|\mathbf h_j\|\mathbf e_{ji}]$. Their original model used an "edge network" producing a matrix from $\mathbf e_{ji}$ that multiplies $\mathbf h_j$, and a GRU update; the concatenation-MLP form is simpler and equally common today.

We test it on a synthetic chemistry task with a known answer: each "molecule" is a random tree of 4–12 atoms of three types with bond orders 1 or 2, and its "energy" is a sum over bonds of a table $\varepsilon(\text{type}_i,\text{type}_j)\times\text{order}$. The target is **extensive** and depends on edge features, so the right model sums messages that see both atom types and the bond order, then sum-pools. We compare sum and mean pooling.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

eps = torch.tensor([[1.0, 2.0, -1.0], [2.0, 0.5, 1.5], [-1.0, 1.5, 3.0]])   # bond energy table

def make_molecule():
    n = int(torch.randint(4, 13, (1,)))
    parents = torch.tensor([int(torch.randint(0, i, (1,))) for i in range(1, n)])
    child = torch.arange(1, n)
    types = torch.randint(3, (n,))
    order = torch.randint(1, 3, (n - 1,)).float()
    energy = (eps[types[child], types[parents]] * order).sum()
    und = torch.stack([child, parents])
    return {"x": F.one_hot(types, 3).float(), "edge_index": torch.cat([und, und.flip(0)], 1),
            "edge_attr": torch.cat([order, order]).unsqueeze(1), "y": energy.view(1)}

def collate(items):
    sizes = torch.tensor([g["x"].size(0) for g in items])
    offsets = torch.cumsum(sizes, 0) - sizes
    return {"x": torch.cat([g["x"] for g in items]),
            "edge_index": torch.cat([g["edge_index"] + o for g, o in zip(items, offsets)], 1),
            "edge_attr": torch.cat([g["edge_attr"] for g in items]),
            "batch": torch.repeat_interleave(torch.arange(len(items)), sizes),
            "y": torch.cat([g["y"] for g in items]), "B": len(items)}

train = [make_molecule() for _ in range(512)]
test = collate([make_molecule() for _ in range(256)])

class MPNN(nn.Module):
    def __init__(self, pool, hidden=32):
        super().__init__()
        self.pool = pool
        self.embed = nn.Linear(3, hidden)
        self.msg = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.upd = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU())
        self.out = nn.Linear(hidden, 1)
    def forward(self, g):
        h = self.embed(g["x"])
        src, dst = g["edge_index"]
        m = self.msg(torch.cat([h[dst], h[src], g["edge_attr"]], dim=1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        h = self.upd(torch.cat([h, agg], dim=1))
        node_out = self.out(h).squeeze(1)                           # per-node contribution
        total = torch.zeros(g["B"]).index_add_(0, g["batch"], node_out)
        if self.pool == "mean":
            total = total / torch.bincount(g["batch"], minlength=g["B"])
        return total

for pool in ["sum", "mean"]:
    torch.manual_seed(1)
    model = MPNN(pool)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(400):
        idx = torch.randint(len(train), (32,))
        g = collate([train[i] for i in idx])
        loss = F.mse_loss(model(g), g["y"])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mae = (model(test) - test["y"]).abs().mean().item()
    print(f"{pool}-pooling: test MAE {mae:.3f}   (target std {test['y'].std().item():.2f})")
```

**What you should see.** After 400 steps, sum pooling reaches a test MAE of about **1.03** on targets with a standard deviation of 6.90, while mean pooling is stuck at about **3.56**. (A longer run or a wider model brings the sum-pooling error down much further; the gap between the two poolings remains.)

Each bond appears as two directed edges, so the model's sum over nodes of per-node contributions can represent "half of each bond's energy at each end": exactly the decomposition $E=\sum_i\varepsilon_i$ that interatomic potentials use ([Chapter 28](28-ml-interatomic-potentials.md)). Mean pooling divides by the atom count and must then *multiply back* by a size it cannot see, so it fails on an extensive target however long it trains. Conversely, for an intensive target (say, energy per atom), sum pooling would have to learn to divide by $N$, which it also cannot do exactly; normalize the target or pick the matching pooling.

---

## 17.8 Geometric graphs: molecules and crystals

For atomistic systems, the graph is not given: it is built from positions $\mathbf r_i\in\mathbb R^3$ by connecting atoms closer than a **cutoff radius** $r_c$ (a **radius graph**). Edge features are then geometric: the displacement $\mathbf r_{ij}=\mathbf r_j-\mathbf r_i$ and the distance $r_{ij}=\|\mathbf r_{ij}\|$.

**Crystals** add **periodic boundary conditions** (PBC). A crystal is a unit cell with lattice vectors $\mathbf a_1,\mathbf a_2,\mathbf a_3$ (rows of the cell matrix $\mathbf C$) and $N$ atoms inside; atom $j$ has images at $\mathbf r_j+\mathbf n\mathbf C$ for all integer vectors $\mathbf n$. The neighbor list must include images:

- **Minimum image convention** (orthorhombic cells, cutoff less than half the shortest cell length): wrap each displacement into the cell, $\mathbf r_{ij}\leftarrow\mathbf r_{ij}-\mathbf L\,\mathrm{round}(\mathbf r_{ij}/\mathbf L)$. Each pair appears at most once.
- **Image enumeration** (general cells, any cutoff): loop over shifts $\mathbf n\in\{-k,\dots,k\}^3$ and keep all (atom, image) pairs within $r_c$, excluding an atom with itself at zero shift. The same pair can then appear several times with different shifts, which is physically correct in small cells.

Each edge stores its integer shift $\mathbf n$, so the displacement can be recomputed differentiably as $\mathbf r_j+\mathbf n\mathbf C-\mathbf r_i$ when positions or the cell require gradients (for forces and stress).

```python
import itertools, math
import torch

def radius_graph_pbc(pos, cell, cutoff, k=1):
    """All pairs (i, j, shift) with |r_j + shift @ cell - r_i| < cutoff."""
    shifts = torch.tensor(list(itertools.product(range(-k, k + 1), repeat=3)), dtype=pos.dtype)
    images = pos[None, :, :] + (shifts @ cell)[:, None, :]           # (S, N, 3)
    d = images[:, None, :, :] - pos[None, :, None, :]                # (S, N_i, N_j, 3)
    dist = d.norm(dim=-1)
    zero = (shifts.abs().sum(1) == 0)[:, None, None]
    self_pair = torch.eye(pos.size(0), dtype=torch.bool)[None]
    keep = (dist < cutoff) & ~(zero & self_pair)
    s, i, j = keep.nonzero(as_tuple=True)
    return torch.stack([j, i]), shifts[s], dist[s, i, j]             # edge j -> i

# fcc lattice, a = 3.6 (copper-like, in angstrom), 2x2x2 conventional cells = 32 atoms
a = 3.6
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
grid = torch.tensor(list(itertools.product(range(2), repeat=3)), dtype=torch.float)
pos = ((grid[:, None, :] + basis[None]).reshape(-1, 3) * a)
cell = torch.eye(3) * 2 * a
for rc in [3.0, 4.0, 4.6]:
    ei, sh, dist = radius_graph_pbc(pos, cell, rc)
    nn_count = torch.bincount(ei[1], minlength=32)
    print(f"cutoff {rc}: edges {ei.size(1)}, neighbors per atom {nn_count.unique().tolist()}, "
          f"distinct distances {sorted(set(round(x, 3) for x in dist.tolist()))}")
print(f"expected shells: a/sqrt2 = {a / math.sqrt(2):.3f} (12), a = {a:.3f} (6), a*sqrt(3/2) = {a * math.sqrt(1.5):.3f} (24)")

# minimum image convention for an orthorhombic box gives the same first shell
L = torch.diag(cell)
d = pos[None, :, :] - pos[:, None, :]
d = d - L * torch.round(d / L)
dist_mic = d.norm(dim=-1) + torch.eye(32) * 1e9
print("minimum image, neighbors within 3.0:", (dist_mic < 3.0).sum(1).unique().tolist())

# a tiny primitive cell where one pair appears with several shifts
prim = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * a
ei, sh, dist = radius_graph_pbc(torch.zeros(1, 3), prim, 3.0)
print("primitive fcc cell, 1 atom: edges", ei.size(1), "all to itself via shifts, e.g.", sh[:3].tolist())
```

**What you should see.** With $r_c=3.0$ every atom has exactly 12 neighbors at $a/\sqrt2=2.546$ (384 directed edges for 32 atoms); with $r_c=4.0$ the second shell of 6 neighbors at $a=3.6$ is added (18 per atom, 576 edges); with $r_c=4.6$ the third shell of 24 at $a\sqrt{3/2}=4.409$ gives 42 per atom and 1,344 edges. These are the textbook fcc coordination shells 12, 6, 24. The minimum image convention agrees on the first shell (12 neighbors). In the one-atom primitive cell, all 12 neighbors are images of the atom itself, reached through shifts such as $(-1,0,0)$, $(-1,0,1)$ and $(-1,1,0)$.

The primitive-cell result is the important subtlety: with one atom per cell, *every* neighbor is an image of the atom itself, and a naive "no self-edges" rule would delete all of them. Always exclude only the zero-shift self-pair. Production codes (for example the neighbor lists of ASE or matscipy) use cell lists to make the construction $O(N)$ instead of our $O(N^2\times 27)$ broadcast, which only scales to a few thousand atoms.

!!! warning "Cutoffs larger than the cell"
    With `k=1` the function only looks one cell away in each direction. If the cutoff exceeds the distance between opposite faces of the cell (for skewed cells, this can be much smaller than the lattice-vector length), neighbors two or more cells away are silently missed. Compute $k$ from the face distances $1/\|\mathbf b_m\|$ of the reciprocal vectors, or assert that the cutoff is small enough.

---
## 17.9 Invariant networks for atomistic systems, and forces by autograd

The energy of an isolated system of atoms is invariant under **translations**, **rotations**, **reflections** (together the Euclidean group E(3)) and **permutations of identical atoms**. Forces $\mathbf F_i=-\partial E/\partial\mathbf r_i$ are then **equivariant**: rotating the system rotates every force vector. The simplest way to build these symmetries in is to let the network see only **distances**, which are E(3)-invariant, and to aggregate with permutation-invariant sums. This is the design of SchNet (Schütt et al., 2017) and its descendants:

1. Expand each distance in a set of **radial basis functions** (RBF), for example Gaussians $\exp(-\gamma(r_{ij}-\mu_k)^2)$ on a grid of centers $\mu_k$, so a linear layer can represent smooth functions of distance.
2. Multiply by a **smooth cutoff** $f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]$ for $r<r_c$ and 0 beyond. A hard cutoff makes the energy jump whenever an atom crosses $r_c$, which produces infinite forces and breaks energy conservation in molecular dynamics.
3. **Continuous-filter convolution**: the message is $\mathbf m_{j\to i}=\mathbf W(\mathbf h_j)\odot\boldsymbol\phi(\mathrm{RBF}(r_{ij}))\,f_c(r_{ij})$, a filter generated from the distance.
4. Sum atomic contributions: $E=\sum_i\varepsilon(\mathbf h_i)$.

Forces come for free from autograd: compute $E$ from positions with `requires_grad=True` and call `torch.autograd.grad(E, pos, create_graph=True)`. Keeping `create_graph=True` lets us train on forces, which requires differentiating the force with respect to parameters (a second-order derivative; [Chapter 5](05-autograd-advanced.md)). Because $E$ depends only on differences $\mathbf r_j-\mathbf r_i$, the forces automatically sum to zero (Newton's third law), and they are exactly the gradient of an energy, hence conservative.

```python
import math
import torch, torch.nn as nn
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)                 # float64 for clean symmetry checks

class RBF(nn.Module):
    def __init__(self, n=16, cutoff=5.0):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0, cutoff, n))
        self.gamma, self.cutoff = 10.0 / cutoff, cutoff
    def forward(self, r):
        fc = 0.5 * (torch.cos(math.pi * r / self.cutoff) + 1) * (r < self.cutoff)
        return torch.exp(-self.gamma * (r.unsqueeze(-1) - self.mu) ** 2) * fc.unsqueeze(-1)

class SchNetLite(nn.Module):
    def __init__(self, n_types=2, hidden=32, n_rbf=16, cutoff=5.0, n_layers=2):
        super().__init__()
        self.cutoff = cutoff
        self.embed = nn.Embedding(n_types, hidden)
        self.rbf = RBF(n_rbf, cutoff)
        self.filters = nn.ModuleList([nn.Sequential(nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                                      for _ in range(n_layers)])
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, z, pos):
        N = pos.size(0)
        i, j = torch.triu_indices(N, N, 1)
        src, dst = torch.cat([i, j]), torch.cat([j, i])          # all pairs, both directions
        r = (pos[src] - pos[dst]).norm(dim=-1)
        keep = r < self.cutoff
        src, dst, r = src[keep], dst[keep], r[keep]
        e = self.rbf(r)
        h = self.embed(z)
        for filt, lin in zip(self.filters, self.lins):
            m = lin(h)[src] * filt(e)
            h = h + torch.zeros_like(h).index_add_(0, dst, m)
        return self.out(h).sum()

def random_rotation():
    Q, R = torch.linalg.qr(torch.randn(3, 3))
    return Q * torch.sign(torch.diagonal(R))                 # uniformly random orthogonal matrix

model = SchNetLite()
z = torch.tensor([0, 1, 0, 0, 1, 1])
pos = torch.randn(6, 3) * 1.5

def energy_and_forces(z, pos):
    pos = pos.clone().requires_grad_(True)
    E = model(z, pos)
    (F,) = torch.autograd.grad(E, pos, create_graph=True)
    return E, -F

E, F = energy_and_forces(z, pos)
Q, t = random_rotation(), torch.randn(3)
perm = torch.randperm(6)
E2, F2 = energy_and_forces(z[perm], pos[perm] @ Q.T + t)
print(f"energy {E.item():.6f} | after rotation+translation+permutation {E2.item():.6f}")
print("forces equivariant:", torch.allclose(F2, F[perm] @ Q.T, atol=1e-10), "| det Q =", round(torch.det(Q).item(), 3))
print("sum of forces:", F.sum(0).abs().max().item())

# finite-difference check of one force component
h = 1e-5
dp = torch.zeros_like(pos); dp[2, 1] = h
fd = -(model(z, pos + dp) - model(z, pos - dp)) / (2 * h)
print(f"autograd F[2,y] = {F[2, 1].item():.8f}, finite difference = {fd.item():.8f}")

# smooth vs hard cutoff: move one atom across r_c and look for jumps
x = torch.linspace(4.9, 5.1, 2001)
def pair_energy(r, smooth):
    fc = 0.5 * (torch.cos(math.pi * r / 5.0) + 1) * (r < 5.0) if smooth else (r < 5.0).double()
    return torch.exp(-0.5 * r) * fc
for smooth in [True, False]:
    jump = pair_energy(x, smooth).diff().abs().max().item()
    print(f"{'smooth' if smooth else 'hard  '} cutoff: largest energy step across r_c = {jump:.2e}")
```

**What you should see.** The energy is 1.026865 before and after a random rotation, translation and permutation (identical to all printed digits), and the transformed forces equal the rotated, permuted original forces (`True`); this particular random matrix happens to be a proper rotation (det = 1.0). The net force is $3.5\times10^{-18}$, zero to float64 precision. The autograd force component $F_{2,y}=-0.00647257$ agrees with the central finite difference to all eight printed digits. Moving a pair across the cutoff, the smooth cutoff changes the energy by at most $1.7\times10^{-7}$ between neighboring grid points, while the hard cutoff jumps by 0.082, a discontinuity that would show up as an infinite force.

This block is a template for testing *any* atomistic model: invariance of the energy, equivariance of the forces, zero net force, and a finite-difference check of the autograd forces, all in float64 so the tolerances can be tight. A model that passes them is guaranteed to give conservative, symmetric forces in a molecular-dynamics simulation.

!!! note "Reflections and chirality"
    The random orthogonal matrix may have determinant $-1$ (a reflection). Distance-based models are invariant under reflections too, so they assign **the same energy to a molecule and its mirror image**. For energies of isolated molecules that is physically right (enantiomers have equal energies), but properties that differ between enantiomers (optical rotation, binding to a chiral pocket) cannot be learned by an E(3)-invariant model; they need SE(3) features such as signed volumes (triple products). Exercise 17.12 and the quiz return to this point.

---

## 17.10 E(3)-equivariant layers: EGNN

Distances alone discard **directional** information. Angles can be added through three-body terms (DimeNet uses distances and angles), but a more general route is to carry **vector features** that rotate with the system. An **equivariant** layer $f$ satisfies $f(\mathbf R\mathbf x+\mathbf t)=\mathbf Rf(\mathbf x)+\mathbf t$ for vector outputs (positions) and $f(\mathbf R\mathbf x+\mathbf t)=f(\mathbf x)$ for scalar outputs.

The **E(n) equivariant graph neural network** (EGNN; Satorras, Hoogeboom and Welling, 2021) achieves this with a strikingly simple update that uses only invariant quantities to compute coefficients and only relative vectors to move positions:

$$
\begin{aligned}
\mathbf m_{ij} &= \phi_e\big(\mathbf h_i,\mathbf h_j,\|\mathbf x_i-\mathbf x_j\|^2\big)\\
\mathbf x_i' &= \mathbf x_i + \frac{1}{N-1}\sum_{j\ne i}(\mathbf x_i-\mathbf x_j)\,\phi_x(\mathbf m_{ij})\\
\mathbf h_i' &= \phi_h\Big(\mathbf h_i,\sum_{j\ne i}\mathbf m_{ij}\Big).
\end{aligned}
$$

Why it works: $\phi_e$ and $\phi_x$ see only invariants, so the scalar weights $\phi_x(\mathbf m_{ij})$ are unchanged by a rotation; the relative vectors $\mathbf x_i-\mathbf x_j$ rotate with the system and are translation-invariant. A sum of rotated vectors times invariant weights is a rotated vector. The $\mathbf x_i$ term carries the translation.

More expressive equivariant networks (Tensor Field Networks, NequIP, MACE) use **spherical harmonics** and tensor products to carry features of higher angular momentum ($\ell=1$ vectors, $\ell=2$ tensors, ...), which the `e3nn` library implements. EGNN is the gateway: once you can test equivariance numerically, you can build and debug any of them.

```python
import torch, torch.nn as nn
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

class EGNNLayer(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.phi_e = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.phi_x = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.phi_h = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
    def forward(self, h, x, edge_index):
        src, dst = edge_index                                  # message j -> i
        rel = x[dst] - x[src]                                  # x_i - x_j
        d2 = (rel ** 2).sum(-1, keepdim=True)
        m = self.phi_e(torch.cat([h[dst], h[src], d2], dim=-1))
        deg = torch.bincount(dst, minlength=x.size(0)).clamp_min(1).unsqueeze(1)
        x_new = x + torch.zeros_like(x).index_add_(0, dst, rel * self.phi_x(m)) / deg
        h_new = h + self.phi_h(torch.cat([h, torch.zeros_like(h).index_add_(0, dst, m)], dim=-1))
        return h_new, x_new

class EGNN(nn.Module):
    def __init__(self, n_layers=3, hidden=16):
        super().__init__()
        self.embed = nn.Linear(1, hidden)
        self.layers = nn.ModuleList([EGNNLayer(hidden) for _ in range(n_layers)])
    def forward(self, z, x, edge_index):
        h = self.embed(z)
        for layer in self.layers:
            h, x = layer(h, x, edge_index)
        return h, x

N = 7
i, j = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
edge_index = torch.stack([j[i != j], i[i != j]])               # fully connected, no self-loops
z = torch.randn(N, 1); x = torch.randn(N, 3)
model = EGNN()
h1, x1 = model(z, x, edge_index)

Q, R = torch.linalg.qr(torch.randn(3, 3)); Q = Q * torch.sign(torch.diagonal(R))
t = torch.randn(3)
h2, x2 = model(z, x @ Q.T + t, edge_index)
print("h invariant:", torch.allclose(h1, h2, atol=1e-10))
print("x equivariant:", torch.allclose(x2, x1 @ Q.T + t, atol=1e-10))

# a non-equivariant baseline: an MLP on raw coordinates
mlp = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 3))
y1, y2 = mlp(x), mlp(x @ Q.T + t)
print(f"plain MLP equivariance error: {(y2 - (y1 @ Q.T + t)).abs().max().item():.3f}")

# mirror images: a chiral arrangement and its reflection get identical invariant features
chiral = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
mirror = chiral * torch.tensor([-1., 1., 1.])
zc = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
ic, jc = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
ei4 = torch.stack([jc[ic != jc], ic[ic != jc]])
ha, _ = model(zc, chiral, ei4); hb, _ = model(zc, mirror, ei4)
vol = lambda p: torch.det(p[1:] - p[0]).item()
print("same invariant features for mirror images:", torch.allclose(ha, hb, atol=1e-12),
      "| signed volumes:", vol(chiral), vol(mirror))
```

**What you should see.** The scalar features are invariant and the coordinates equivariant to $10^{-10}$ (both `True`), for random, untrained weights. A plain MLP on coordinates violates equivariance by about 2.2. The chiral four-atom arrangement and its mirror image (signed volumes $+6$ and $-6$) get *identical* invariant features: the EGNN cannot tell enantiomers apart.

A plain MLP on coordinates would need to *learn* rotational symmetry from data augmentation, and would satisfy it only approximately; the EGNN satisfies it exactly by construction, for any weights, even before training. That built-in symmetry is the main reason equivariant models are so data-efficient for molecules and materials.

```python
# no-check
# Higher-order equivariant features with e3nn (not installed in the course environment)
from e3nn import o3
irreps_in = o3.Irreps("8x0e + 4x1o")          # 8 scalars and 4 vectors per atom
sh = o3.spherical_harmonics([0, 1, 2], edge_vec, normalize=True)   # l = 0, 1, 2 edge features
tp = o3.FullyConnectedTensorProduct(irreps_in, "1x0e + 1x1o + 1x2e", "8x0e + 4x1o")
```

---

## 17.11 Practical issues: over-squashing, depth, scale

**Over-squashing** (Alon and Yahav, 2021) is different from over-smoothing. When the $k$-hop neighborhood of a node grows exponentially (trees, molecules with long chains feeding a bottleneck), the information of exponentially many nodes must be compressed into one fixed-size vector after $k$ layers. The sensitivity $\|\partial\mathbf h_i^{(L)}/\partial\mathbf x_j\|$ of node $i$ to a distant node $j$ becomes tiny, so long-range dependencies cannot be learned. Remedies: rewiring the graph (adding edges across bottlenecks, guided by graph curvature), **virtual nodes** connected to all nodes, or global attention layers (graph transformers) alongside message passing.

The sensitivity can be measured directly with autograd, a technique worth knowing for any architecture:

```python
import torch
torch.manual_seed(0)

def binary_tree(depth):
    n = 2 ** (depth + 1) - 1
    child = torch.arange(1, n); parent = (child - 1) // 2
    und = torch.stack([child, parent])
    return torch.cat([und, und.flip(0)], 1), n

def gcn_propagate(x, edge_index, n, layers):
    loops = torch.arange(n).repeat(2, 1)
    ei = torch.cat([edge_index, loops], 1)
    deg = torch.bincount(ei[1], minlength=n).float()
    w = (deg[ei[0]] * deg[ei[1]]).rsqrt().unsqueeze(1)
    for _ in range(layers):
        x = torch.tanh(torch.zeros_like(x).index_add_(0, ei[1], x[ei[0]] * w))
    return x

for depth in [2, 4, 6]:
    ei, n = binary_tree(depth)
    x = torch.randn(n, 1) * 0.1
    leaves = torch.arange(2 ** depth - 1, n)
    for virtual in [False, True]:
        e, m = ei, n
        if virtual:                                          # one extra node linked to all
            v = torch.full((n,), n)
            e = torch.cat([ei, torch.stack([torch.arange(n), v]), torch.stack([v, torch.arange(n)])], 1)
            m = n + 1
        xin = torch.cat([x, torch.zeros(m - n, 1)]).requires_grad_(True)
        out = gcn_propagate(xin, e, m, layers=depth)
        (g,) = torch.autograd.grad(out[0, 0], xin)
        print(f"depth {depth} ({len(leaves):2d} leaves), virtual node {str(virtual):5s}: "
              f"mean |d root / d leaf| = {g[leaves].abs().mean().item():.2e}")
```

**What you should see.** Without a virtual node, the average sensitivity of the root to a leaf falls from $1.0\times10^{-1}$ (depth 2, 4 leaves) to $6.3\times10^{-3}$ (depth 4) and $4.0\times10^{-4}$ (depth 6, 64 leaves): roughly a factor of 4 per extra level, because each level doubles the number of leaves sharing the same bottleneck and the normalization divides each contribution. A virtual node barely matters for shallow trees but raises the depth-6 sensitivity tenfold, to $4.3\times10^{-3}$, by providing a two-hop shortcut from every leaf to the root.

**Scaling to large graphs.** Full-batch training on a graph with millions of nodes does not fit in memory: activations of every layer for every node are stored for backward. Standard approaches: **neighbor sampling** (GraphSAGE; sample at most $k$ neighbors per node per layer for a mini-batch of target nodes; Exercise 17.8), **cluster/subgraph sampling** (ClusterGCN, GraphSAINT), and **precomputed propagation** (SGC, SIGN: compute $\hat A^k\mathbf X$ once, then train an MLP). For many small graphs, the batching of 17.6 suffices.

**Performance notes.** The cost of message passing is dominated by moving $E\times F$ message tensors; keep messages narrow (transform before propagate), fuse gather–compute–scatter where possible (`torch.compile` can fuse elementwise work around `index_add_`, and PyG/DGL provide fused sparse kernels), and remember that `torch.sparse.mm` is an alternative to scatter for linear aggregations.

**Normalization and regularization.** BatchNorm over the nodes of a batch works for many tasks; LayerNorm is safer when graph sizes vary widely. DropEdge (randomly removing edges during training) regularizes and reduces over-smoothing. For node classification, keep validation and test nodes unlabeled during training, but remember they are *present* in the graph (transductive setting), which is legitimate but must be reported.

---
## 17.12 Worked examples

### Worked example 17.1 — Link prediction with a GCN encoder

**Link prediction** asks which missing edges exist: recommendations, protein interactions, predicted bonds. The standard recipe (graph auto-encoder; Kipf and Welling, 2016) is: encode nodes with a GNN, score a pair with a decoder such as the dot product $s_{ij}=\mathbf z_i^\top\mathbf z_j$, and train with binary cross-entropy against **negative samples** (random non-edges). The protocol details matter as much as the model:

- Remove the held-out test edges from the graph used for message passing; otherwise the encoder sees the answer.
- Sample fresh negatives every epoch.
- Report ROC-AUC (the probability that a random positive outranks a random negative), and compare against heuristics: here, the "common neighbors" count.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

N, C = 300, 3
y = torch.arange(N) % C
P = torch.where(y[:, None] == y[None, :], 0.06, 0.004)
upper = torch.triu(torch.rand(N, N) < P, diagonal=1)
und = upper.nonzero().T                                       # each undirected edge once (i < j)
perm = torch.randperm(und.size(1))
n_test = und.size(1) // 10
test_pos, train_und = und[:, perm[:n_test]], und[:, perm[n_test:]]
train_ei = torch.cat([train_und, train_und.flip(0)], 1)       # message-passing graph without test edges
x = torch.cat([F.one_hot(y, C).float() * 1.0 + torch.randn(N, C), torch.randn(N, 13)], 1)

def sample_negatives(n):
    i, j = torch.randint(N, (2, 3 * n))
    ok = (i != j) & ~upper[torch.minimum(i, j), torch.maximum(i, j)]   # not an edge of the full graph
    return torch.stack([i[ok], j[ok]])[:, :n]
test_neg = sample_negatives(n_test)

def gcn_norm(ei):
    ei = torch.cat([ei, torch.arange(N).repeat(2, 1)], 1)
    deg = torch.bincount(ei[1], minlength=N).float()
    return ei, (deg[ei[0]] * deg[ei[1]]).rsqrt().unsqueeze(1)
ei, w = gcn_norm(train_ei)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(16, 32), nn.Linear(32, 16)
    def prop(self, h):
        return torch.zeros_like(h).index_add_(0, ei[1], h[ei[0]] * w)
    def forward(self, x):
        return self.prop(self.l2(F.relu(self.prop(self.l1(x)))))

def auc(pos_score, neg_score):
    diff = pos_score[:, None] - neg_score[None, :]
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()

enc = Encoder()
opt = torch.optim.Adam(enc.parameters(), lr=0.01)
for epoch in range(101):
    z = enc(x)
    pos = train_und
    neg = sample_negatives(pos.size(1))
    s_pos = (z[pos[0]] * z[pos[1]]).sum(1)
    s_neg = (z[neg[0]] * z[neg[1]]).sum(1)
    loss = F.binary_cross_entropy_with_logits(torch.cat([s_pos, s_neg]),
                                              torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)]))
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 25 == 0:
        with torch.no_grad():
            z = enc(x)
            a = auc((z[test_pos[0]] * z[test_pos[1]]).sum(1), (z[test_neg[0]] * z[test_neg[1]]).sum(1))
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}  test AUC {a:.3f}")

# heuristic baseline: number of common neighbors in the training graph
A_tr = torch.zeros(N, N); A_tr[train_ei[1], train_ei[0]] = 1
cn = lambda e: (A_tr[e[0]] * A_tr[e[1]]).sum(1)
print(f"common-neighbors baseline test AUC {auc(cn(test_pos), cn(test_neg)):.3f}")
print(f"test positives {test_pos.size(1)}, test negatives {test_neg.size(1)}")
```

**What you should see.** The test AUC rises from 0.528 at initialization to about 0.69 after 25 epochs and peaks at 0.707 at epoch 50, then drifts down to about 0.68 while the training loss keeps falling (0.50–0.51): the encoder starts to fit the specific training edges. In a real project you would hold out a separate validation edge set and stop at its best AUC. The common-neighbors heuristic reaches only 0.561 on the same 96 positive and 96 negative test pairs.

The dot-product decoder rewards nodes whose embeddings point the same way, which on a homophilous graph means "same community": the GCN has learned the community structure from features plus graph, and generalizes to edges it never saw. The common-neighbors heuristic is weak here because the graph is sparse (mean degree about 6), so most true pairs share no neighbor in the training graph and get a tied score of zero; on denser social graphs such heuristics are surprisingly hard to beat, and should always be reported.

### Worked example 17.2 — Energies and forces of Lennard-Jones clusters

We train an invariant network on 6-atom Lennard-Jones clusters, $E=\sum_{i<j}4\big[(1/r_{ij})^{12}-(1/r_{ij})^6\big]$ in reduced units, near the octahedral global minimum, and compare **energy-only** training with **energy + force** training. Each configuration provides one energy but 18 force components, so force matching gives far more information per sample. Because all clusters have the same size, we can use dense pairwise tensors of shape `(B, N, N)` instead of edge lists, a common simplification for small systems.

```python
import math
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

N = 6
a = 2 ** (1 / 6) / math.sqrt(2)                               # octahedron with nearest distance 2^(1/6)
base = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * a

def lj_energy(pos):                                           # pos: (B, N, 3)
    r = torch.cdist(pos, pos) + torch.eye(N) * 1e6            # large diagonal -> no self-interaction
    return (4 * (r ** -12 - r ** -6)).triu(1).sum((1, 2))

def make_data(B, noise=0.05):
    pos = (base + noise * torch.randn(B, N, 3)).requires_grad_(True)
    E = lj_energy(pos)
    (g,) = torch.autograd.grad(E.sum(), pos)
    return pos.detach(), E.detach(), -g

pos_tr, E_tr, F_tr = make_data(256)
pos_te, E_te, F_te = make_data(128)
mu, sd = E_tr.mean(), E_tr.std()
print(f"energy mean {mu:.3f}, std {sd:.3f}; force component std {F_tr.std():.3f}")

class DenseSchNet(nn.Module):
    def __init__(self, hidden=32, n_rbf=16, cutoff=2.5):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.5, cutoff, n_rbf))
        self.cutoff = cutoff
        self.h0 = nn.Parameter(torch.randn(hidden) * 0.1)        # one atom type
        self.filt = nn.ModuleList([nn.Sequential(nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(2)])
        self.lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, pos):
        B = pos.size(0)
        diff = pos[:, :, None, :] - pos[:, None, :, :]
        r = (diff.pow(2).sum(-1) + torch.eye(N)).sqrt()        # +eye avoids sqrt(0) gradients
        fc = 0.5 * (torch.cos(math.pi * r / self.cutoff) + 1) * (r < self.cutoff) * (1 - torch.eye(N))
        e = torch.exp(-4.0 * (r.unsqueeze(-1) - self.mu) ** 2) * fc.unsqueeze(-1)   # (B, N, N, K)
        h = self.h0.expand(B, N, -1)
        for filt, lin in zip(self.filt, self.lin):
            h = h + (filt(e) * lin(h)[:, None, :, :]).sum(2)    # sum over neighbors j
        return self.out(h).sum((1, 2))

def predict(model, pos):
    pos = pos.clone().requires_grad_(True)
    E = model(pos) * sd + mu
    (g,) = torch.autograd.grad(E.sum(), pos, create_graph=model.training)
    return E, -g

for w_force in [0.0, 1.0]:
    torch.manual_seed(1)
    model = DenseSchNet()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
    for step in range(300):
        idx = torch.randint(256, (32,))
        E, Fp = predict(model, pos_tr[idx])
        loss = ((E - E_tr[idx]) / sd).pow(2).mean() + w_force * ((Fp - F_tr[idx]) / sd).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    E, Fp = predict(model, pos_te)
    print(f"force weight {w_force}: test energy MAE {(E - E_te).abs().mean():.4f}, "
          f"force MAE {(Fp - F_te).abs().mean():.4f}")
```

**What you should see.** The energies have mean $-10.544$ and standard deviation 2.044 (reduced units), and force components have a standard deviation of 13.3. Energy-only training reaches a test energy MAE of 0.8285 and a force MAE of 5.96; adding the force term improves **both**: energy MAE 0.3686 and force MAE 3.29. The forces act as 18 extra labels per configuration that constrain the *shape* of the energy surface, not just its values, which also helps the energies.

Two implementation details carry over to every machine-learned potential:

- **The `+ eye` inside the square root.** The distance of an atom to itself is 0, and the gradient of $\sqrt{x}$ at 0 is infinite; even though the self-pair is masked out afterwards, $0\times\infty$ gives NaN in the backward pass. Adding 1 on the diagonal before the square root (or masking before taking it) keeps gradients finite. This is the most common source of NaN forces.
- **`create_graph=True` only when training.** Force training needs the graph of the force computation to backpropagate the force loss into the weights. At evaluation we only need the forces' values, so we skip building that graph, which saves memory and time.

### Worked example 17.3 — A crystal-graph model of energy per atom and the equation of state

Now the periodic case. We generate strained and rattled fcc Lennard-Jones crystals (4-atom conventional cells, cutoff $2.5\sigma$ with the energy shifted to vanish at the cutoff), build periodic radius graphs with image shifts, and train an invariant model to predict the **energy per atom** (an intensive quantity, so we mean-pool). Finally, we use the model to compute the **equation of state** $E(a)$ for the unstrained lattice and compare its minimum with the exact one.

```python
import itertools, math
import torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)

rc = 2.5
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
shifts_all = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), dtype=torch.float)

def pbc_edges(pos, cell):
    images = pos[None] + (shifts_all @ cell)[:, None]                    # (S, n, 3)
    d = (images[:, None] - pos[None, :, None]).norm(dim=-1)              # (S, n_i, n_j)
    self_pair = (shifts_all.abs().sum(1) == 0)[:, None, None] & torch.eye(len(pos), dtype=torch.bool)
    s, i, j = ((d < rc) & ~self_pair).nonzero(as_tuple=True)
    return i, j, s

def lj_per_atom(pos, cell):
    i, j, s = pbc_edges(pos, cell)
    r = (pos[j] + shifts_all[s] @ cell - pos[i]).norm(dim=-1)
    shift = 4 * (rc ** -12 - rc ** -6)
    return 0.5 * (4 * (r ** -12 - r ** -6) - shift).sum() / len(pos)   # 0.5: each pair counted twice

def make_crystal(a, strain=0.01, rattle=0.02):
    eps = strain * torch.randn(3, 3); eps = 0.5 * (eps + eps.T)
    cell = a * (torch.eye(3) + eps)
    pos = basis @ cell + rattle * torch.randn(4, 3)
    return pos, cell

data = []
for _ in range(160):
    a = 1.45 + 0.35 * torch.rand(1).item()
    pos, cell = make_crystal(a)
    i, j, s = pbc_edges(pos, cell)
    r = (pos[j] + shifts_all[s] @ cell - pos[i]).norm(dim=-1)
    data.append((r, i, lj_per_atom(pos, cell)))
train, test = data[:128], data[128:]
y_tr = torch.stack([d[2] for d in train]); mu, sd = y_tr.mean(), y_tr.std()
print(f"edges per structure ~{sum(len(d[0]) for d in data) / len(data):.0f}; "
      f"energy/atom mean {mu:.3f}, std {sd:.3f}")

class CrystalNet(nn.Module):
    def __init__(self, hidden=32, n_rbf=20):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.8, rc, n_rbf))
        self.h0 = nn.Parameter(torch.randn(hidden) * 0.1)
        self.filt = nn.Sequential(nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.lin = nn.Linear(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, r, i, batch, n_atoms, n_graphs):
        fc = 0.5 * (torch.cos(math.pi * r / rc) + 1)
        e = torch.exp(-10.0 * (r.unsqueeze(-1) - self.mu) ** 2) * fc.unsqueeze(-1)
        h = self.h0.expand(n_atoms, -1)
        h = h + torch.zeros_like(h).index_add_(0, i, self.filt(e) * self.lin(h)[i])
        atom_e = self.out(h).squeeze(1)
        return torch.zeros(n_graphs).index_add_(0, batch, atom_e) / 4.0   # mean over 4 atoms

def collate(items):
    r = torch.cat([d[0] for d in items])
    i = torch.cat([d[1] + 4 * k for k, d in enumerate(items)])           # offset atom indices
    batch = torch.arange(len(items)).repeat_interleave(4)
    return r, i, batch, 4 * len(items), len(items), torch.stack([d[2] for d in items])

model = CrystalNet()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
for step in range(400):
    idx = torch.randint(len(train), (16,)).tolist()
    r, i, batch, na, ng, y = collate([train[k] for k in idx])
    loss = ((model(r, i, batch, na, ng) * sd + mu - y) / sd).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
with torch.no_grad():
    r, i, batch, na, ng, y = collate(test)
    print(f"test MAE {((model(r, i, batch, na, ng) * sd + mu) - y).abs().mean():.4f} per atom")

    # equation of state of the perfect lattice: model vs exact
    grid = torch.linspace(1.48, 1.75, 28)
    exact, pred = [], []
    for a in grid:
        pos, cell = basis * a, torch.eye(3) * a
        exact.append(lj_per_atom(pos, cell).item())
        ii, jj, ss = pbc_edges(pos, cell)
        rr = (pos[jj] + shifts_all[ss] @ cell - pos[ii]).norm(dim=-1)
        pred.append((model(rr, ii, torch.zeros(4, dtype=torch.long), 4, 1) * sd + mu).item())
    exact, pred = torch.tensor(exact), torch.tensor(pred)
    print(f"exact minimum a = {grid[exact.argmin()]:.3f} (E = {exact.min():.3f}); "
          f"model minimum a = {grid[pred.argmin()]:.3f} (E = {pred.min():.3f})")
```

**What you should see.** Each structure has about 247 directed edges (4 atoms, each with roughly 62 neighbors within $2.5\sigma$, counting periodic images). Energies per atom have mean $-6.302$ and standard deviation 0.785. After 400 steps the test MAE is 0.0838 per atom, about a tenth of the spread. The exact equation of state of the perfect lattice has its minimum at $a=1.550$ with $E=-7.463$ per atom; the model puts it at $a=1.570$ with $E=-7.418$, two grid steps (0.02) away: a lattice-constant error of about 1.3% and an energy error of 0.045 per atom at the minimum.

The ingredients are those of real crystal-graph networks (CGCNN, MEGNet, M3GNet, MACE): periodic radius graphs with image shifts, distance expansions with smooth cutoffs, and per-atom readout. Note how the model was trained on *strained and rattled* structures yet answers a question about *perfect* lattices: this works because the perfect lattices lie inside the training distribution of local environments. Asking for $a=1.3$ (strong compression, outside the training range) would be an extrapolation, and the model's answer would be unreliable; that is the main failure mode of machine-learned potentials ([Chapter 28](28-ml-interatomic-potentials.md) and [Chapter 30](30-uncertainty-bayesian.md) discuss how to detect it).

---
## 17.13 Exercises with full solutions

**Exercise 17.1 ★ — Edge-list hygiene.** Write `to_undirected(edge_index, N)` that adds reverse edges, removes duplicates and self-loops, and returns edges sorted by (target, source). Test it on `[[0, 1, 1, 2, 3], [1, 0, 2, 2, 0]]` with $N=4$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def to_undirected(edge_index, N):
    ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    ei = ei[:, ei[0] != ei[1]]                        # drop self-loops
    key = ei[1] * N + ei[0]                           # sort by target, then source
    key = torch.unique(key)                           # unique also sorts
    return torch.stack([key % N, key // N])

ei = torch.tensor([[0, 1, 1, 2, 3], [1, 0, 2, 2, 0]])
out = to_undirected(ei, 4)
print(out.tolist())
print("edges:", out.size(1), "| symmetric:", set(map(tuple, out.T.tolist())) == set(map(tuple, out.flip(0).T.tolist())))
```

Line by line: concatenating the flipped list adds every reverse edge; the boolean mask removes the self-loop `2 -> 2`; encoding each edge as the single integer `target * N + source` turns de-duplication and sorting into one call to `torch.unique` (which returns sorted values), and decoding with `%` and `//` recovers the pair. The input contains the pair 0–1 twice and 3–0 once, so the result has three undirected edges, i.e. six directed ones: `[[1, 3, 0, 2, 1, 0], [0, 0, 1, 1, 2, 3]]`. Encoding pairs as integers is a common trick because `torch.unique(..., dim=1)` on 2-D tensors is slower.

</details>

**Exercise 17.2 ★ — Mean aggregation three ways.** For a random directed graph, compute neighbor-mean aggregation (a) with `index_add_` and `bincount`, (b) with `scatter_reduce(..., "mean")`, and (c) densely with $D^{-1}A\mathbf X$. Verify all three agree, including for a node with no incoming edges.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
N, E, F = 6, 12, 3
ei = torch.randint(N - 1, (2, E))                    # node 5 never appears
x = torch.randn(N, F)
src, dst = ei
a = torch.zeros(N, F).index_add_(0, dst, x[src]) / torch.bincount(dst, minlength=N).clamp_min(1).unsqueeze(1)
b = torch.zeros(N, F).scatter_reduce(0, dst.unsqueeze(1).expand(-1, F), x[src], "mean", include_self=False)
A = torch.zeros(N, N).index_put_((dst, src), torch.ones(E), accumulate=True)   # counts multi-edges
c = (A / A.sum(1, keepdim=True).clamp_min(1)) @ x
print(torch.allclose(a, b), torch.allclose(a, c), "| isolated node row:", a[5].tolist())
```

Line by line: (a) sums messages then divides by in-degree; `clamp_min(1)` avoids $0/0$ for node 5. (b) `scatter_reduce` with `"mean"` and `include_self=False` averages only the scattered values; untouched rows keep their initial zeros. (c) builds the dense adjacency with `accumulate=True`, so repeated random edges count with multiplicity exactly as in (a) and (b), then row-normalizes. All three agree (`True True`), and the isolated node gets zeros. If you build `A` with plain assignment instead of accumulation, duplicate edges count once and (c) differs: a reminder that random edge lists can contain multi-edges.

</details>

**Exercise 17.3 ★ — Attention pooling.** Implement a graph readout $\mathbf g=\sum_{i\in G}\mathrm{softmax}_i(\mathbf w^\top\mathbf h_i)\,\mathbf h_i$, where the softmax runs over the nodes of each graph separately (use the `batch` vector). Check the weights sum to 1 per graph and that the readout is invariant to permuting nodes within the batch.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
batch = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
h = torch.randn(9, 4); w = torch.randn(4)

def attention_pool(h, batch, w):
    B = int(batch.max()) + 1
    s = h @ w
    smax = torch.full((B,), float("-inf")).scatter_reduce(0, batch, s, "amax")
    ex = (s - smax[batch]).exp()
    alpha = ex / torch.zeros(B).index_add_(0, batch, ex)[batch]
    return torch.zeros(B, h.size(1)).index_add_(0, batch, alpha.unsqueeze(1) * h), alpha

g, alpha = attention_pool(h, batch, w)
print("weights per graph:", torch.zeros(3).index_add_(0, batch, alpha).tolist())
perm = torch.randperm(9)
g2, _ = attention_pool(h[perm], batch[perm], w)
print("permutation invariant:", torch.allclose(g, g2))
```

Line by line: the score is a scalar per node; the per-graph maximum (via `scatter_reduce` with `"amax"`) is subtracted for stability, exactly as in the GAT segment softmax; dividing by the per-graph sum gives weights that sum to 1 in each graph (`[1.0, 1.0, 1.0]` up to round-off); the weighted sum is scattered by graph. Permuting nodes together with their `batch` entries leaves every graph's multiset of nodes unchanged, so the readout is identical.

</details>

**Exercise 17.4 ★ — Why the renormalization trick?** For a bipartite graph (a 6-cycle), compute the eigenvalues of $D^{-1/2}AD^{-1/2}$ (no self-loops) and of $\hat D^{-1/2}\hat A\hat D^{-1/2}$ (with self-loops). Apply each operator 51 times to a random vector and explain the behavior.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
N = 6
A = torch.zeros(N, N)
for i in range(N):
    A[i, (i + 1) % N] = A[(i + 1) % N, i] = 1
def norm(M):
    d = M.sum(1)
    return M / torch.sqrt(d[:, None] * d[None, :])
P0, P1 = norm(A), norm(A + torch.eye(N))
print("no self-loops  :", [round(v, 3) for v in torch.linalg.eigvalsh(P0).tolist()])
print("with self-loops:", [round(v, 3) for v in torch.linalg.eigvalsh(P1).tolist()])
x = torch.randn(N)
for name, P in [("no self-loops", P0), ("with self-loops", P1)]:
    x50, x51 = torch.linalg.matrix_power(P, 50) @ x, torch.linalg.matrix_power(P, 51) @ x
    print(f"{name:15s}: x50 = {[round(v, 3) for v in x50.tolist()]}  ||x51 - x50|| = {(x51 - x50).norm():.3f}")
```

Line by line: without self-loops, the bipartite cycle has eigenvalues from $-1$ to $1$; the eigenvalue $-1$ belongs to the alternating vector $(+,-,+,-,\dots)$, which flips sign at every application, so repeated propagation **oscillates** instead of converging ($\|x_{51}-x_{50}\|$ stays large). With self-loops the spectrum shrinks to $[-1/3, 1]$ (for a 2-regular graph an eigenvalue $\lambda$ of $D^{-1/2}AD^{-1/2}$ becomes $(2\lambda+1)/3$), the alternating mode decays, and repeated propagation converges to the stationary vector (constant here, because all degrees are equal). Stacking GCN layers is repeated propagation, so the renormalization trick keeps deep stacks numerically tame.

</details>

**Exercise 17.5 ★★ — Static versus dynamic attention.** On a complete graph, show that for the original GAT scoring $e_{ij}=\mathrm{LeakyReLU}(\mathbf a_{\text{dst}}^\top\mathbf W\mathbf h_i+\mathbf a_{\text{src}}^\top\mathbf W\mathbf h_j)$ the neighbor with the highest score is the **same for every query node** $i$, while GATv2 ($e_{ij}=\mathbf a^\top\mathrm{LeakyReLU}(\mathbf W_1\mathbf h_i+\mathbf W_2\mathbf h_j)$) can rank neighbors differently for different queries.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
N, d = 8, 4
h = torch.randn(N, d)
W = torch.randn(d, d); a_src, a_dst = torch.randn(d), torch.randn(d)
e_gat = F.leaky_relu((h @ W @ a_dst)[:, None] + (h @ W @ a_src)[None, :], 0.2)   # (query i, key j)
e_gat.fill_diagonal_(float("-inf"))
W1, W2, a = torch.randn(d, d), torch.randn(d, d), torch.randn(d)
e_v2 = F.leaky_relu((h @ W1)[:, None, :] + (h @ W2)[None, :, :], 0.2) @ a
e_v2.fill_diagonal_(float("-inf"))
print("GAT   argmax per query:", e_gat.argmax(1).tolist())
print("GATv2 argmax per query:", e_v2.argmax(1).tolist())
```

Line by line: in GAT the score is a monotone function (LeakyReLU) of a sum whose query part is a constant shift for each row, so within each row the ordering of keys is the ordering of $\mathbf a_{\text{src}}^\top\mathbf W\mathbf h_j$, the same for all rows. The only exception is the query itself, which we excluded from its own row with the diagonal mask: that is why the printed GAT argmax is the same node for every query except that node's own row. In GATv2 the nonlinearity acts *before* the dot product with $\mathbf a$, so the ranking depends on the query; the printed argmaxes vary across rows. This is the "static attention" limitation identified by Brody, Alon and Yahav (2022).

</details>

**Exercise 17.6 ★★ — 1-WL and two real molecules.** Decalin and bicyclopentyl are two different $\mathrm{C}_{10}$ ring systems: decalin is two fused six-membered rings; bicyclopentyl is two five-membered rings joined by a single bond. Build both carbon skeletons and show that 1-WL (and therefore any MPNN on the bond graph without extra features) cannot distinguish them. Then add per-node cycle-membership counts and show the difference becomes visible.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def und(pairs):
    e = torch.tensor(pairs).T
    return torch.cat([e, e.flip(0)], 1)

# decalin: ring 0-1-2-3-4-5 and ring 4-5-6-7-8-9 share the bond 4-5
decalin = und([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (4, 6), (6, 7), (7, 8), (8, 9), (9, 5)])
# bicyclopentyl: ring 0-1-2-3-4, ring 5-6-7-8-9, bridge 0-5
bicyclo = und([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 8), (8, 9), (9, 5), (0, 5)])

def wl(g1, g2, init1, init2, rounds=4):
    """Joint 1-WL refinement of two graphs on 10 nodes; returns their sorted colors."""
    nb = [[] for _ in range(20)]
    for ei, o in [(g1, 0), (g2, 10)]:
        for j, i in ei.T.tolist():
            nb[i + o].append(j + o)
    colors = [hash(c) for c in list(init1) + list(init2)]
    for _ in range(rounds):
        sig = [(colors[i], tuple(sorted(colors[j] for j in nb[i]))) for i in range(20)]
        pal = {s: k for k, s in enumerate(sorted(set(sig)))}       # shared palette
        colors = [pal[s] for s in sig]
    return sorted(colors[:10]), sorted(colors[10:])

print("edges:", decalin.size(1) // 2, bicyclo.size(1) // 2)
a, b = wl(decalin, bicyclo, [0] * 10, [0] * 10)
print("plain 1-WL distinguishes:", a != b)

def cycle_feature(ei, N, k):                       # closed walks of length k from each node
    A = torch.zeros(N, N); A[ei[1], ei[0]] = 1
    return torch.diagonal(torch.linalg.matrix_power(A, k)).long().tolist()

for k in [5, 6]:
    print(f"closed {k}-walks, decalin: {cycle_feature(decalin, 10, k)}")
    print(f"closed {k}-walks, bicyclo: {cycle_feature(bicyclo, 10, k)}")
init_d = list(zip(cycle_feature(decalin, 10, 5), cycle_feature(decalin, 10, 6)))
init_b = list(zip(cycle_feature(bicyclo, 10, 5), cycle_feature(bicyclo, 10, 6)))
a, b = wl(decalin, bicyclo, init_d, init_b)
print("1-WL with cycle features distinguishes:", a != b)
```

Line by line: both skeletons have 10 atoms and 11 bonds, with two atoms of degree 3 adjacent to each other and eight of degree 2, arranged so that every color-refinement round produces the same histograms. The diagonal of $A^k$ counts closed walks of length $k$ starting and ending at each node; a node on a 5-ring has nonzero closed 5-walk counts, which odd-length walks cannot produce in decalin, whose graph is bipartite. Using these counts as initial colors breaks the tie. This is the idea behind substructure-counting features and positional encodings that lift GNNs beyond 1-WL.

</details>

**Exercise 17.7 ★★ — GraphSAGE neighbor sampling.** For a mini-batch of 4 target nodes in the SBM graph of 17.3, sample at most 5 neighbors per node for layer 2 and at most 5 for layer 1, and build the 2-hop computation subgraph with relabeled node indices. Report the number of nodes and edges, and compare to the full 2-hop neighborhood.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
N, C = 300, 3
y = torch.arange(N) % C
P = torch.where(y[:, None] == y[None, :], 0.06, 0.004)
upper = torch.triu(torch.rand(N, N) < P, diagonal=1)
A = upper | upper.T
nbrs = [A[i].nonzero().flatten() for i in range(N)]

def sample_layer(targets, k, g):
    src, dst = [], []
    for t in targets.tolist():
        nb = nbrs[t]
        if len(nb) > k:
            nb = nb[torch.randperm(len(nb), generator=g)[:k]]
        src.append(nb); dst.append(torch.full((len(nb),), t))
    return torch.cat(src), torch.cat(dst)

g = torch.Generator().manual_seed(0)
targets = torch.tensor([0, 1, 2, 3])
s2, d2 = sample_layer(targets, 5, g)                         # edges into the targets (last layer)
hop1 = torch.unique(torch.cat([targets, s2]))
s1, d1 = sample_layer(hop1, 5, g)                            # edges into hop-1 nodes (first layer)
nodes = torch.unique(torch.cat([hop1, s1]))
relabel = torch.full((N,), -1); relabel[nodes] = torch.arange(len(nodes))
layer1 = torch.stack([relabel[s1], relabel[d1]]); layer2 = torch.stack([relabel[s2], relabel[d2]])
print(f"sampled: {len(nodes)} nodes, layer-1 edges {layer1.size(1)}, layer-2 edges {layer2.size(1)}")
full1 = torch.unique(torch.cat([targets] + [nbrs[t] for t in targets.tolist()]))
full2 = torch.unique(torch.cat([full1] + [nbrs[t] for t in full1.tolist()]))
print(f"full 2-hop neighborhood: {len(full2)} nodes")
print("all relabeled indices valid:", bool((layer1 >= 0).all() and (layer2 >= 0).all()))
```

Line by line: sampling proceeds from the targets outward: the last layer needs messages into the targets, so we sample their neighbors first; the first layer needs messages into all of those (hop-1) nodes. Each layer has its own edge list, which is how GraphSAGE mini-batches work (a "block" per layer). `torch.unique` collects the node set; the `relabel` vector maps global ids to local ones so the subgraph's features can be gathered as `x[nodes]`. The sampled computation graph is smaller than the full 2-hop neighborhood (printed below); on power-law graphs with hubs the saving is dramatic, since a single hub can make the full 2-hop neighborhood the whole graph.

</details>

**Exercise 17.8 ★★ — Breaking permutation equivariance by accident.** A colleague appends the node index `torch.arange(N)` as a feature "to help the model". Show that the model's graph-level output then changes when the same graph is relabeled, and explain why this is harmful.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.manual_seed(0)
N = 6
und = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
ei = torch.cat([und, und.flip(0)], 1)
x = torch.randn(N, 3)
lin = nn.Linear(4, 8); readout = nn.Linear(8, 1)

def model(x, ei, add_index):
    feats = torch.cat([x, torch.arange(N, dtype=torch.float).unsqueeze(1)], 1) if add_index else torch.cat([x, torch.zeros(N, 1)], 1)
    h = torch.relu(lin(feats))
    h = h + torch.zeros_like(h).index_add_(0, ei[1], h[ei[0]])
    return readout(h.sum(0))

perm = torch.randperm(N); inv = torch.empty_like(perm); inv[perm] = torch.arange(N)
for add_index in [False, True]:
    a, b = model(x, ei, add_index), model(x[perm], inv[ei], add_index)
    print(f"index feature {add_index}: output {a.item():+.4f} vs relabeled {b.item():+.4f}")
```

Line by line: without the index feature, relabeling the same graph gives the same output to all printed digits. With it, the output depends on the arbitrary numbering, so the "same molecule" read from two files with different atom orders gets two different predictions. The model can also memorize training labels by node index, which does not transfer to new graphs. If you need positional information, use permutation-*equivariant* encodings (Laplacian eigenvectors with sign flipping, random-walk return probabilities, the cycle counts of Exercise 17.6), never raw indices.

</details>

**Exercise 17.9 ★★ — APPNP against over-smoothing.** Personalized PageRank propagation iterates $\mathbf Z^{(k+1)}=(1-\alpha)\hat A_{\text{norm}}\mathbf Z^{(k)}+\alpha\mathbf X$. Using the SBM of 17.3's over-smoothing demo, compare the class separation after 64 iterations with $\alpha=0$ (plain propagation) and $\alpha=0.1$.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
N, C = 300, 3
y = torch.arange(N) % C
P = torch.where(y[:, None] == y[None, :], 0.06, 0.004)
upper = torch.triu(torch.rand(N, N) < P, diagonal=1)
A = (upper | upper.T).float()
A_hat = A + torch.eye(N); d = A_hat.sum(1)
A_norm = A_hat / torch.sqrt(d[:, None] * d[None, :])

def class_separation(X):
    Z = X / d.sqrt().unsqueeze(1)
    means = torch.stack([Z[y == c].mean(0) for c in range(C)])
    within = torch.stack([Z[y == c].var(0).sum() for c in range(C)]).mean()
    return ((means - means.mean(0)) ** 2).sum().item() / within.item()

X = torch.randn(N, 8) + 2.0 * torch.nn.functional.one_hot(y, C).float().repeat(1, 3)[:, :8]
for alpha in [0.0, 0.1]:
    Z = X.clone()
    for k in range(64):
        Z = (1 - alpha) * A_norm @ Z + alpha * X
    print(f"alpha={alpha}: class separation after 64 steps {class_separation(Z):.3f}")
```

Line by line: the same graph, features and separation measure as in 17.3. With $\alpha=0$ the iteration is plain diffusion and separation collapses (0.016, as before). With teleport probability $\alpha=0.1$ the fixed point is $\mathbf Z^*=\alpha\,[I-(1-\alpha)\hat A_{\text{norm}}]^{-1}\mathbf X$, a weighted sum of all propagation depths with geometrically decaying weights; it never forgets the input, and the class separation stays high (5.846 after 64 steps, versus 0.016 without teleport). APPNP (Gasteiger et al., 2019) uses exactly this propagation after an MLP, decoupling the number of propagation steps from the number of learnable layers.

</details>

**Exercise 17.10 ★★ — Graph classification with GIN: which readout?** Generate 400 random graphs: half are single cycles of length 8–16 ("rings"), half are paths of the same lengths with one extra random chord ("chains"). Train a 3-layer GIN with jumping-knowledge readout (pool every layer), once with **sum** pooling and once with **max** pooling, and compare test accuracies. Explain the result.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)

def ring(n):
    a = torch.arange(n); return torch.stack([a, (a + 1) % n])
def chain(n):
    a = torch.arange(n - 1); e = torch.stack([a, a + 1])
    i = int(torch.randint(0, n - 3, (1,))); j = int(torch.randint(i + 2, n, (1,)))
    return torch.cat([e, torch.tensor([[i], [j]])], 1)

graphs = []
for k in range(400):
    n = int(torch.randint(8, 17, (1,)))
    e = ring(n) if k % 2 == 0 else chain(n)
    graphs.append((torch.cat([e, e.flip(0)], 1), n, k % 2))
perm = torch.randperm(400).tolist()
train, test = [graphs[i] for i in perm[:300]], [graphs[i] for i in perm[300:]]
print("edges per node, rings vs chains:",
      sum(e.size(1) / 2 / n for e, n, c in graphs if c == 0) / 200,
      sum(e.size(1) / 2 / n for e, n, c in graphs if c == 1) / 200)

def collate(items):
    sizes = torch.tensor([n for _, n, _ in items]); off = sizes.cumsum(0) - sizes
    ei = torch.cat([e + o for (e, _, _), o in zip(items, off)], 1)
    batch = torch.repeat_interleave(torch.arange(len(items)), sizes)
    return ei, batch, int(sizes.sum()), torch.tensor([c for _, _, c in items])

class GIN(nn.Module):
    def __init__(self, pool, hidden=32, layers=3):
        super().__init__()
        self.pool = pool
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(1 if l == 0 else hidden, hidden), nn.ReLU(),
                                                 nn.Linear(hidden, hidden)) for l in range(layers)])
        self.head = nn.Linear(hidden * layers, 2)
    def readout(self, h, batch):
        B = int(batch.max()) + 1
        if self.pool == "sum":
            return torch.zeros(B, h.size(1)).index_add_(0, batch, h)
        return torch.full((B, h.size(1)), -1e9).scatter_reduce(0, batch.unsqueeze(1).expand_as(h), h, "amax")
    def forward(self, ei, batch, n):
        h, outs = torch.ones(n, 1), []
        for mlp in self.mlps:
            h = mlp(h + torch.zeros_like(h).index_add_(0, ei[1], h[ei[0]]))
            outs.append(self.readout(h, batch))
        return self.head(torch.cat(outs, 1))               # jumping knowledge: all layers

for pool in ["sum", "max"]:
    torch.manual_seed(1)
    model = GIN(pool); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(150):
        idx = torch.randint(300, (32,)).tolist()
        ei, batch, n, yb = collate([train[i] for i in idx])
        loss = F.cross_entropy(model(ei, batch, n), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        ei, batch, n, yb = collate(test)
        print(f"{pool}-pooling: test accuracy {(model(ei, batch, n).argmax(1) == yb).float().mean():.3f}")
```

Line by line: rings have all degrees 2; chains have endpoints of degree 1 and chord ends of degree 3 (unless the chord touches an endpoint). But both classes have **exactly one edge per node** (printed: 1.0 and 1.0): a path with $n-1$ edges plus one chord has $n$ edges, like a ring. By the handshake lemma, $\sum_i\deg(i)=2E=2n$ in both classes, so the sum over nodes of any *affine* function of the degree is identical for a ring and a chain of the same size. Sum pooling can still separate them, but only through the genuinely nonlinear part of the learned functions of degree, a small signal on top of large size-dependent features: the optimization is ill-conditioned and, depending on the seed, the model may stay near chance. Max pooling asks a different question, "does *any* node look unusual?", which is exactly the motif-detection question here: a degree-1 or degree-3 node exists in every chain and in no ring, so max pooling separates the classes reliably. Choose the readout that matches the question: sum for extensive quantities and counts, mean for intensive quantities, max for presence of a motif.

</details>

**Exercise 17.11 ★★★ — Stress from autograd.** For the 4-atom fcc LJ cell of Worked Example 17.3, compute the energy as a function of a homogeneous strain $\boldsymbol\varepsilon$ applied to both cell and positions, $\mathbf C(\boldsymbol\varepsilon)=\mathbf C(I+\boldsymbol\varepsilon)$, $\mathbf r(\boldsymbol\varepsilon)=\mathbf r(I+\boldsymbol\varepsilon)$, and get the stress $\sigma=\frac1\Omega\partial E/\partial\boldsymbol\varepsilon$ at $\boldsymbol\varepsilon=0$ by autograd. Check it against finite differences, and find the lattice constant where the pressure $-\mathrm{tr}\,\sigma/3$ vanishes.

<details markdown="1"><summary>Solution</summary>

```python
import itertools
import torch
torch.set_default_dtype(torch.float64)
rc = 2.5
basis = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
shifts = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), dtype=torch.float64)

def energy(pos, cell):
    images = pos[None] + (shifts @ cell)[:, None]
    d = (images[:, None] - pos[None, :, None]).norm(dim=-1)
    mask = (d < rc) & ~((shifts.abs().sum(1) == 0)[:, None, None] & torch.eye(4, dtype=torch.bool))
    r = d[mask]
    return 0.5 * (4 * (r ** -12 - r ** -6) - 4 * (rc ** -12 - rc ** -6)).sum()

def stress(a):
    cell0 = torch.eye(3) * a; pos0 = basis * a
    eps = torch.zeros(3, 3, requires_grad=True)
    F = torch.eye(3) + eps
    E = energy(pos0 @ F, cell0 @ F)
    (dE,) = torch.autograd.grad(E, eps)
    return dE / torch.det(cell0), E

s, E = stress(1.55)
h = 1e-6
num = (energy(basis * 1.55 * (1 + h), torch.eye(3) * 1.55 * (1 + h)) -
       energy(basis * 1.55 * (1 - h), torch.eye(3) * 1.55 * (1 - h))) / (2 * h) / 1.55 ** 3
print(f"stress diagonal {s.diagonal().tolist()}")
print(f"trace of dE/deps / volume: autograd {s.trace().item():.6f}, finite diff {num.item():.6f}")
lo, hi = 1.50, 1.60
for _ in range(40):                                  # bisection on the pressure
    mid = 0.5 * (lo + hi)
    p = -stress(mid)[0].trace().item() / 3
    lo, hi = (mid, hi) if p > 0 else (lo, mid)
print(f"zero-pressure lattice constant a0 = {mid:.5f}")
```

Line by line: we apply the same deformation gradient $I+\boldsymbol\varepsilon$ to positions and cell, so the crystal deforms homogeneously; `torch.autograd.grad` with respect to the strain gives $\partial E/\partial\varepsilon_{\alpha\beta}$, the virial, which divided by the volume is the stress. For cubic symmetry the diagonal components are equal. A uniform scaling $a\to a(1+h)$ corresponds to $\boldsymbol\varepsilon=hI$, so its derivative equals the *trace* of $\partial E/\partial\boldsymbol\varepsilon$; the finite difference confirms the autograd value. Bisection on the pressure finds the zero-pressure lattice constant, consistent with the energy minimum near 1.55 found in Worked Example 17.3. Every machine-learned potential that supports variable-cell relaxation computes stress exactly this way.

</details>

**Exercise 17.12 ★★★ — An equivariant dipole moment.** Predict a dipole vector $\boldsymbol\mu=\sum_iq_i\mathbf r_i$ with charges $q_i$ from an invariant network. (a) Show that unconstrained charges make $\boldsymbol\mu$ depend on the choice of origin. (b) Enforce charge neutrality by subtracting the mean charge, and verify that $\boldsymbol\mu$ is then translation-invariant and rotation-equivariant. (c) Explain why a reflection flips the dipole even though the charges are reflection-invariant.

<details markdown="1"><summary>Solution</summary>

```python
import torch, torch.nn as nn
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
N = 5
pos = torch.randn(N, 3); z = torch.randn(N, 4)
net = nn.Sequential(nn.Linear(4 + 1, 16), nn.Tanh(), nn.Linear(16, 1))

def charges(z, pos):
    d = torch.cdist(pos, pos)
    env = (torch.exp(-d) - torch.eye(N)).sum(1, keepdim=True)   # invariant environment descriptor
    return net(torch.cat([z, env], 1)).squeeze(1)

def dipole(z, pos, neutral):
    q = charges(z, pos)
    if neutral:
        q = q - q.mean()
    return (q.unsqueeze(1) * pos).sum(0)

Q, R = torch.linalg.qr(torch.randn(3, 3)); Q = Q * torch.sign(torch.diagonal(R))
if torch.det(Q) < 0:
    Q[:, 0] = -Q[:, 0]                                   # make it a proper rotation
t = torch.tensor([3.0, -1.0, 2.0])
for neutral in [False, True]:
    mu = dipole(z, pos, neutral)
    print(f"neutral={neutral}: translation-invariant {torch.allclose(dipole(z, pos + t, neutral), mu)}, "
          f"rotation-equivariant {torch.allclose(dipole(z, pos @ Q.T, neutral), mu @ Q.T)}, total charge {charges(z, pos).sum().item() if not neutral else 0.0:.3f}")
Mr = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
print("reflection: mu(reflected) == reflected mu:", torch.allclose(dipole(z, pos @ Mr.T, True), dipole(z, pos, True) @ Mr.T))
```

Line by line: the charges come from invariant inputs (species features and a sum of $e^{-r}$ over neighbors), so they are unchanged by rotations, translations and reflections. (a) Translating by $\mathbf t$ adds $(\sum_iq_i)\,\mathbf t$ to $\boldsymbol\mu$, so unless the total charge vanishes the dipole depends on the origin (`False`). (b) Subtracting the mean charge enforces $\sum_iq_i=0$ and the translation term disappears (`True`); rotation equivariance holds in both cases because each $\mathbf r_i$ rotates and $q_i$ does not. (c) The dipole is a polar vector, a weighted sum of positions: reflecting positions reflects $\boldsymbol\mu$, and the check prints `True`. Contrast with an *axial* vector such as a magnetic moment, which does not flip like this under reflections; predicting axial quantities requires features of the corresponding parity (e3nn's "1e" rather than "1o" irreps).

</details>

**Exercise 17.13 ★★★ — When the minimum image fails.** For a strongly sheared (triclinic) cell, compare neighbor counts from the minimum image convention applied in fractional coordinates with the exact image enumeration of 17.8, for a cutoff below the shortest lattice vector length.

<details markdown="1"><summary>Solution</summary>

```python
import itertools
import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
cell = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.5, 0.0], [0.0, 0.0, 1.0]])   # strongly sheared
pos = torch.rand(6, 3) @ cell
rc = 0.6
print("lattice vector lengths:", cell.norm(dim=1).tolist())

# exact: enumerate images
sh = torch.tensor(list(itertools.product(range(-3, 4), repeat=3)), dtype=torch.float64)
d = (pos[None, None] + (sh @ cell)[:, None, None] - pos[None, :, None]).norm(dim=-1)   # (S, i, j)
self_pair = (sh.abs().sum(1) == 0)[:, None, None] & torch.eye(6, dtype=torch.bool)
exact = ((d < rc) & ~self_pair).sum((0, 2))

# minimum image in fractional coordinates
frac = pos @ torch.linalg.inv(cell)
df = frac[None, :, :] - frac[:, None, :]
df = df - torch.round(df)
dm = (df @ cell).norm(dim=-1) + torch.eye(6) * 1e9
mic = (dm < rc).sum(1)
print("exact neighbor counts:", exact.tolist())
print("minimum-image counts :", mic.tolist())
inv = torch.linalg.inv(cell)
print("perpendicular widths of the cell:", (1 / inv.norm(dim=0)).tolist())
```

Line by line: wrapping fractional differences into $[-\tfrac12,\tfrac12)$ picks the nearest image *in fractional coordinates*, which is not the nearest in Cartesian space for skewed cells, and it can return at most one image per pair. Image enumeration with enough shells finds all images within the cutoff. The printed counts differ for at least some atoms. The relevant length is not the lattice-vector length but the perpendicular width of the cell, $1/\|\mathbf b_m\|$ with $\mathbf b_m$ the columns of $\mathbf C^{-1}$: here the second width is only 0.5, less than twice the cutoff, which is exactly when the minimum image convention becomes invalid. Production neighbor lists compute these widths and enumerate the needed number of shells.

</details>

**Exercise 17.14 ★★★ — Order-dependent float sums.** Scatter-add on GPUs uses atomic additions whose order varies, so results can differ in the last bits. Reproduce the phenomenon on CPU by summing the same float32 messages into one node in different orders, and compare with float64.

<details markdown="1"><summary>Solution</summary>

```python
import torch
torch.manual_seed(0)
msgs = torch.randn(10000) * torch.logspace(-3, 3, 10000)        # wide dynamic range
idx = torch.zeros(10000, dtype=torch.long)
results = set()
for k in range(5):
    p = torch.randperm(10000)
    out = torch.zeros(1).index_add_(0, idx, msgs[p].unsqueeze(1).squeeze(1))
    results.add(out.item())
ref = msgs.double().sum().item()
print(f"distinct float32 results over 5 orders: {len(results)}")
print(f"spread {max(results) - min(results):.3e}, float64 reference {ref:.6f}, "
      f"max float32 error {max(abs(r - ref) for r in results):.3e}")
```

Line by line: floating-point addition is not associative, so summing the same numbers in a different order changes rounding. With values spanning six orders of magnitude, five random orders give several distinct float32 results, all close to, but not equal to, the float64 sum. Atomic scatter on a GPU performs exactly such order-varying sums. The consequences: run-to-run differences in training curves on GPU, and tests that compare GPU results bit for bit will be flaky. Use tolerances in tests, `torch.use_deterministic_algorithms(True)` when you need bitwise reproducibility (accepting the slowdown), or float64 accumulation for sensitive physical quantities.

</details>

---
## 17.14 Projects

!!! example "Project 17.1 — A message-passing library of your own"
    Turn the `MessagePassing` base class of 17.2 into a small, tested library: GCN, SAGE, GAT/GATv2, GIN and an edge-feature MPNN layer; `to_undirected`, `add_self_loops`, `degree`, segment softmax and pooling utilities; a `collate_graphs` with assertions. Write unit tests for permutation equivariance, agreement with dense reference implementations, and gradient checks (`torch.autograd.gradcheck` in float64). Benchmark scatter-based aggregation against `torch.sparse.mm` for graphs from $10^3$ to $10^6$ edges, with and without `torch.compile`, and report where each wins.

!!! example "Project 17.2 — Equivariant force fields for small molecules (science)"
    Generate a dataset of conformations of a few small molecules with a classical force field you implement yourself (harmonic bonds and angles, Lennard-Jones and Coulomb terms) and sample them with Langevin dynamics at two temperatures. Train (a) the invariant SchNet-like model, (b) EGNN with a scalar energy head, and (c) an invariant model with explicit angle features, on energies and forces. Plot learning curves (force MAE against training set size, log–log) and compare their slopes: equivariant and angular models should be markedly more data-efficient. Finally run NVE molecular dynamics with each learned model and measure energy drift; relate drift to the smoothness of the cutoff and the force errors.

!!! example "Project 17.3 — Crystal-graph property prediction (science)"
    Extend Worked Example 17.3 to binary Lennard-Jones (A/B) alloys on fcc, bcc and simple-cubic lattices with random site occupancy. Predict formation energy per atom and the bulk modulus (from the curvature of $E(V)$ via autograd, Exercise 17.11). Test generalization to an unseen lattice type and to compositions outside the training range, and quantify uncertainty with a deep ensemble ([Chapter 30](30-uncertainty-bayesian.md)). Discuss which errors come from the model and which from extrapolation in composition or structure.

!!! example "Project 17.4 — Beyond 1-WL"
    Build a benchmark of graph pairs that 1-WL cannot distinguish (regular graphs, decalin/bicyclopentyl, strongly regular graphs from the literature). Implement three ways to go beyond message passing: random-walk positional encodings, Laplacian eigenvector encodings with random sign flips during training (and a sign-invariant network), and a simple subgraph GNN (one copy of the graph per marked node). Measure distinguishing power and cost, and test whether the extra power helps on a property-regression task.

---

## 17.15 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Expressivity versus cost: going beyond 1-WL without $O(N^k)$ blow-up | Subgraph GNNs, positional and structural encodings, graph transformers with sparse or linear attention, homomorphism-count features | NeurIPS, ICML, ICLR, LoG |
| Over-squashing and long-range interactions | Curvature-based rewiring, virtual nodes, multiscale and hierarchical message passing, Ewald-type long-range terms in atomistic models | ICLR, NeurIPS, J. Chem. Phys. |
| Data-efficient, accurate and fast equivariant potentials | Higher-order body-ordered messages (MACE-like), Cartesian instead of spherical tensors, foundation models for materials fine-tuned to new chemistries, uncertainty-aware active learning | npj Comput. Mater., Phys. Rev. B, Nature Mach. Intell., NeurIPS |
| Graphs for periodic and magnetic materials | Crystal graphs with full space-group and magnetic-group equivariance, spin-resolved message passing, learning Hamiltonians (tight-binding matrices) instead of energies | Phys. Rev. Lett., Phys. Rev. B, npj Comput. Mater., Nature Comput. Sci. |
| Scaling GNNs to billion-edge graphs | Sampling and partitioning with bounded variance, historical embeddings, distributed sparse kernels, dynamic graphs | KDD, VLDB, MLSys, ICML |

---

## 17.16 Summary

- A graph in PyTorch is `x` `(N, F)`, `edge_index` `(2, E)` of dtype `long` (row 0 = source, row 1 = target) and optional `edge_attr`; undirected edges are stored in both directions.
- Message passing = gather (`x[src]`), message function, scatter (`index_add_`, `scatter_reduce`), update; it is permutation-equivariant by construction, and autograd handles it because gather and scatter are adjoint.
- GCN uses symmetric normalization with self-loops (renormalization trick); it denoises on homophilous graphs and over-smooths when stacked deep, as the spectrum of $\hat A_{\text{norm}}$ predicts.
- GAT learns neighbor weights with a segment softmax (subtract the per-node max); GATv2 fixes GAT's static attention.
- Message-passing GNNs are at most as powerful as 1-WL; sum aggregation (GIN) reaches that bound, mean and max do not. Regular graphs, and molecules such as decalin and bicyclopentyl, defeat 1-WL.
- Batch graphs as one block-diagonal graph with offset indices and a `batch` vector; choose sum, mean or max pooling to match extensive, intensive or motif-presence targets.
- Atomistic graphs come from positions via radius graphs; crystals need periodic images with stored integer shifts (minimum image only for compact cells and small cutoffs).
- Distance-based models are E(3)-invariant (and blind to chirality); EGNN-style layers are E(3)-equivariant; forces and stresses come from autograd, are conservative, and should be tested for symmetry and against finite differences.
- Practical limits: over-squashing, scale (sampling), and nondeterministic atomic scatters on GPUs.

**Quiz:** [100 questions on this chapter](../quizzes/17-graph-neural-networks-quiz.md)

**Further reading:**

- PyTorch documentation: `torch.Tensor.index_add_`, `torch.Tensor.scatter_reduce_`, `torch.sparse`, `torch.use_deterministic_algorithms`, and reproducibility notes ([https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)).
- J. Gilmer, S. Schoenholz, P. Riley, O. Vinyals, G. Dahl, "Neural message passing for quantum chemistry" (2017).
- M. Defferrard, X. Bresson, P. Vandergheynst, "Convolutional neural networks on graphs with fast localized spectral filtering" (2016).
- T. Kipf, M. Welling, "Semi-supervised classification with graph convolutional networks" (2017); "Variational graph auto-encoders" (2016).
- W. Hamilton, R. Ying, J. Leskovec, "Inductive representation learning on large graphs" (GraphSAGE, 2017).
- P. Veličković et al., "Graph attention networks" (2018); S. Brody, U. Alon, E. Yahav, "How attentive are graph attention networks?" (2022).
- K. Xu, W. Hu, J. Leskovec, S. Jegelka, "How powerful are graph neural networks?" (2019); C. Morris et al., "Weisfeiler and Leman go neural" (2019).
- J. Gasteiger, A. Bojchevski, S. Günnemann, "Predict then propagate: graph neural networks meet personalized PageRank" (2019).
- U. Alon, E. Yahav, "On the bottleneck of graph neural networks and its practical implications" (2021).
- K. Schütt et al., "SchNet: a continuous-filter convolutional neural network for modeling quantum interactions" (2017); T. Xie, J. Grossman, "Crystal graph convolutional neural networks" (2018).
- V. G. Satorras, E. Hoogeboom, M. Welling, "E(n) equivariant graph neural networks" (2021); S. Batzner et al., "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials" (NequIP, 2022); I. Batatia et al., "MACE" (2022).
