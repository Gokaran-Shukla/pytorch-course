# Chapter 34 — Tables and recommendations

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Feed categories and numbers from a table to a network, with embeddings and periodic features.
    2. Say when a network is worth it on tables, and when boosted trees are the better choice.
    3. Train a matrix-factorisation model with biases, and control its overfitting.
    4. Learn from clicks instead of ratings, with BPR and with an in-batch softmax.
    5. Correct the popularity bias of in-batch negatives, and measure rankings with hit rate and NDCG.
    6. Evaluate a factorisation machine in linear time.

**Prerequisites:** [Chapter 7](07-nn-module.md), [Chapter 8](08-losses-optimizers.md), [Chapter 21](21-self-supervised-finetuning.md) (InfoNCE).

---

## 34.1 Columns become vectors

A table mixes numbers (price, age) and categories (shop, day). A network needs numbers of a similar size.

**Categories.** One-hot columns for 300 shops give the first layer 300 inputs, of which 299 are 0. An `nn.Embedding(300, 8)` is exactly the product of the one-hot vector with a matrix, computed by a table lookup. The eight numbers are *learned*, and shops with similar effects end up close together. Reserve one index for "unknown", because a new shop will come.

A rule of thumb for the dimension is $\min(50,\ 1.6\,n^{0.56})$, but any number between 4 and 32 usually works. If many categories are rare, use dropout or weight decay on the embedding, or it learns the noise.

**Numbers.** Bring them to mean 0 and standard deviation 1; take the logarithm for long tails. That's often not enough. A network with ReLU units learns smooth, slow functions first, and has trouble with a number whose effect rises and falls several times. **Periodic features** (Gorishniy et al., 2022) help: $x\mapsto[\sin(2\pi c_kx),\cos(2\pi c_kx)]$ with *learned* frequencies $c_k$. It's the same trick as the positional encoding of a transformer.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
n, shops, days = 12000, 300, 7
shop, day = torch.randint(0, shops, (n,)), torch.randint(0, days, (n,))
price = torch.rand(n) * 10
region = torch.randint(0, 4, (shops,))                              # hidden: every shop belongs to a region
weekend = (day >= 5).float()
y = (torch.tensor([0., 2, -1, 1])[region[shop]] * (1 + weekend) + torch.sin(1.5 * price) + 0.3 * torch.randn(n))
tr, te = slice(0, 9000), slice(9000, n)

class TabularNet(nn.Module):
    def __init__(self, emb=8, freqs=16, periodic=True):
        super().__init__()
        self.shop, self.day, self.periodic = nn.Embedding(shops, emb), nn.Embedding(days, 4), periodic
        self.freq = nn.Parameter(torch.randn(freqs) * 0.3)         # learned frequencies for the number
        self.net = nn.Sequential(nn.Linear(emb + 4 + (2 * freqs if periodic else 1), 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 1))
    def forward(self, s, d, p):
        a = 2 * torch.pi * self.freq * p[:, None]
        num = torch.cat([a.sin(), a.cos()], 1) if self.periodic else (p[:, None] - 5) / 3
        return self.net(torch.cat([self.shop(s), self.day(d), num], 1))[:, 0]

def train(model, epochs=25):
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2)
    for ep in range(epochs):
        for i in torch.randperm(9000).split(256):
            loss = F.mse_loss(model(shop[i], day[i], price[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return F.mse_loss(model(shop[te], day[te], price[te]), y[te]).sqrt().item()

onehot = torch.cat([F.one_hot(shop, shops), F.one_hot(day, days), price[:, None], torch.ones(n, 1)], 1).float()
w = torch.linalg.solve(onehot[tr].T @ onehot[tr] + 1.0 * torch.eye(onehot.shape[1]), onehot[tr].T @ y[tr])
print(f"linear model on one-hot columns: RMSE {(onehot[te] @ w - y[te]).pow(2).mean().sqrt():.3f}")
print(f"network, plain number:           RMSE {train(TabularNet(periodic=False)):.3f}")
model = TabularNet(); print(f"network, periodic features:      RMSE {train(model):.3f}   (noise 0.300)")
e = F.normalize(model.shop.weight.detach() - model.shop.weight.detach().mean(0), dim=1)
sim = e @ e.T - 2 * torch.eye(shops)
print(f"nearest neighbour of a shop lies in the same hidden region: {(region[sim.argmax(1)] == region).float().mean():.0%} (chance 25%)")
```

**What you should see.** The linear model fails, because the effect of a shop depends on the day. The network with a plain number is much better, and the periodic features bring it close to the noise. Although nobody mentioned the hidden regions, the nearest neighbour of a shop lies in the same region far more often than by chance: the embedding has discovered a part of them.

---

## 34.2 Networks or trees?

An honest word first. On tables with some thousand rows and mixed columns, gradient-boosted trees (XGBoost, LightGBM, CatBoost) are hard to beat, train in seconds and need little care. Studies that compare many data sets confirm it again and again (Grinsztajn et al., 2022). The reasons: trees don't care about scales, ignore useless columns, and like steps in the target.

Take a network if

- text, images or sequences belong to the row as well, and everything should be trained together,
- some categories have thousands of levels with a lot of data,
- the data arrive as a stream, or there are far too many for memory,
- you need gradients with respect to the inputs, or want to transfer to a related task.

Whatever you choose, **make the boosted tree your baseline**. In many published comparisons it was missing or badly tuned.

---

## 34.3 Matrix factorisation

A shop knows who rated which film. The table of users × items is almost empty. The model:

$$
\hat r_{ui}=\mu+b_u+b_i+\mathbf p_u\cdot\mathbf q_i .
$$

$\mu$ is the overall average, $b_u$ says whether the user is strict, $b_i$ whether the film is popular, and the product says how well taste and film fit. The biases explain a surprisingly large part. In PyTorch it's four embeddings.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(1)
users, items, k = 600, 400, 4
U, V = torch.randn(users, k) * 0.7, torch.randn(items, k) * 0.7
bu, bi = 0.4 * torch.randn(users), 0.5 * torch.randn(items)
n = 30000
u, i = torch.randint(0, users, (n,)), torch.randint(0, items, (n,))
r = 3.5 + bu[u] + bi[i] + (U[u] * V[i]).sum(1) + 0.4 * torch.randn(n)
tr, va = slice(0, 24000), slice(24000, n)

class MF(nn.Module):
    def __init__(self, k, mean):
        super().__init__()
        self.mean = mean
        self.pu, self.qi = nn.Embedding(users, k), nn.Embedding(items, k)
        self.bu, self.bi = nn.Embedding(users, 1), nn.Embedding(items, 1)
        for e in (self.pu, self.qi): nn.init.normal_(e.weight, std=0.1)
        for e in (self.bu, self.bi): nn.init.zeros_(e.weight)
    def forward(self, u, i):
        return self.mean + self.bu(u)[:, 0] + self.bi(i)[:, 0] + (self.pu(u) * self.qi(i)).sum(1)

rmse = lambda a, b: (a - b).pow(2).mean().sqrt().item()
print(f"always the average: {rmse(r[tr].mean().expand(6000), r[va]):.3f}")
for dim, wd in ((0, 0.02), (4, 0.0), (4, 0.02), (32, 0.0), (32, 0.02)):
    m = MF(max(dim, 1), r[tr].mean())
    if dim == 0: m.pu.weight.data.zero_(); m.pu.weight.requires_grad_(False)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], 0.01)
    for ep in range(25):
        for b in torch.randperm(24000).split(512):
            pen = m.pu(u[b]).pow(2).sum(1) + m.qi(i[b]).pow(2).sum(1) + m.bu(u[b])[:, 0] ** 2 + m.bi(i[b])[:, 0] ** 2
            loss = ((m(u[b], i[b]) - r[b]) ** 2 + wd * pen).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        print(f"{dim:2d} factors, penalty {wd:.2f}: training {rmse(m(u[tr], i[tr]), r[tr]):.3f}, new ratings {rmse(m(u[va], i[va]), r[va]):.3f}")
print("noise 0.400")
```

**What you should see.** The biases alone already improve on the average. Four factors, the true number, come close to the noise. With 32 factors the model learns the training ratings by heart: far below the noise in training, and clearly worse on new ratings. The penalty helps, but the right size helps more.

**The penalty belongs to the embeddings that occur.** With `weight_decay` in the optimizer *all* rows shrink in *every* step, also those of users who aren't in the batch. Users with few ratings are then pulled to 0 much too strongly. In the code the penalty is computed from the rows of the batch, so its strength grows with the number of ratings, as in the classical method.

---

## 34.4 Clicks instead of ratings

Usually nobody gives stars. We only see that somebody clicked, and a missing click isn't a "no": perhaps the item was never shown. So don't predict a value, but an *order*: the clicked item should be ranked above others.

**BPR** (Rendle et al., 2009) compares the clicked item $i$ with a random item $j$: $L=-\log\sigma(\hat s_{ui}-\hat s_{uj})$.

**In-batch softmax.** All the other items of the batch serve as negatives: a classification with as many classes as the batch has rows. This is InfoNCE ([Chapter 21](21-self-supervised-finetuning.md)) and costs a single matrix product. But it has a trap. Popular items turn up in the batch more often, *as negatives too*, and are pushed down again and again. The correction (Bengio and Senécal; Yi et al., 2019) subtracts the logarithm of the sampling probability from the score:

$$
s'_{ui}=s_{ui}-\log q_i .
$$

During training only. In use the uncorrected score counts.

**Measuring.** Hide one click per user. *Hit rate at 10*: how often is it among the first ten? *NDCG at 10* also rewards a high rank: $1/\log_2(\text{rank}+1)$, 0 outside the top ten. Rank against *all* items. Ranking against 100 random ones, as in some older papers, can even reverse the order of two methods.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(2)
users, items, k = 1000, 500, 8
U, V = F.normalize(torch.randn(users, k), dim=1), F.normalize(torch.randn(items, k), dim=1)
popularity = -1.0 * torch.arange(1, items + 1).float().log()               # a few items are seen very often
clicks = torch.multinomial((6 * U @ V.T + popularity).softmax(1), 21, replacement=False)
train, test = clicks[:, :20], clicks[:, 20]                                 # 20 clicks to learn from, one to predict
taste = (6 * U @ V.T)

def evaluate(score, at=10):
    s = score.clone(); s.scatter_(1, train, -1e9)                           # never recommend what was already seen
    rank = (s > s.gather(1, test[:, None])).sum(1)
    hit = rank < at
    return hit.float().mean().item(), torch.where(hit, 1 / torch.log2(rank + 2.0), 0.0).mean().item()

count = torch.bincount(train.flatten(), minlength=items).float()
print("most popular items:            hit rate %.3f, NDCG %.3f" % evaluate(count.expand(users, items)))

class Towers(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.u, self.i, self.b = nn.Embedding(users, d), nn.Embedding(items, d), nn.Embedding(items, 1)
        nn.init.normal_(self.u.weight, std=0.1); nn.init.normal_(self.i.weight, std=0.1); nn.init.zeros_(self.b.weight)
    def scores(self):
        return self.u.weight @ self.i.weight.T + self.b.weight.T

pairs = torch.stack([torch.arange(users).repeat_interleave(20), train.flatten()], 1)
logq = (count + 1).log() - (count + 1).sum().log()                          # how often an item turns up in a batch
def fit(kind, epochs=30):
    m = Towers(); opt = torch.optim.AdamW(m.parameters(), 0.01, weight_decay=0.05)
    for ep in range(epochs):
        for b in torch.randperm(len(pairs)).split(500):
            u, i = pairs[b].T
            if kind == "BPR":
                j = torch.randint(0, items, i.shape)                        # a random item as the negative
                d = (m.u(u) * (m.i(i) - m.i(j))).sum(1) + (m.b(i) - m.b(j))[:, 0]
                loss = -F.logsigmoid(d).mean()
            else:                                                           # softmax over the other items of the batch
                s = m.u(u) @ m.i(i).T + m.b(i).T
                if kind == "corrected": s = s - logq[i]
                same = (i[None] == i[:, None]) & ~torch.eye(len(i), dtype=torch.bool)
                loss = F.cross_entropy(s.masked_fill(same, -1e9), torch.arange(len(i)))
            opt.zero_grad(); loss.backward(); opt.step()
    return m.scores().detach()
for kind in ("BPR", "in-batch", "corrected"):
    s = fit(kind); print(f"{kind:30s} hit rate %.3f, NDCG %.3f" % evaluate(s), f"  share of the 50 most popular items in the top 10: {(s.topk(10).indices < 50).float().mean():.2f}")
print("the true model:                hit rate %.3f, NDCG %.3f" % evaluate(taste + popularity))
```

**What you should see.** Without the correction the learned model is no better than a list of the most popular items: it has *unlearned* popularity, as the last column shows. One line repairs it, and it becomes the best of the three. The true model sets the limit: even it finds the hidden click in only four of ten cases, since taste contains chance.

---

## 34.5 Factorisation machines

What if we know more than user and item: the time of day, the device, the last purchase? A **factorisation machine** (Rendle, 2010) gives *every* column $i$ a vector $\mathbf v_i$ and models all the pairs:

$$
\hat y=w_0+\sum_iw_ix_i+\sum_{i<j}(\mathbf v_i\cdot\mathbf v_j)\,x_ix_j .
$$

A free weight for each pair couldn't be learned, because most pairs never occur together. The product of vectors shares strength between them. The double sum looks expensive, but it isn't:

$$
\sum_{i<j}(\mathbf v_i\cdot\mathbf v_j)x_ix_j=\frac12\Big(\Big\|\sum_i\mathbf v_ix_i\Big\|^2-\sum_i\|\mathbf v_i\|^2x_i^2\Big).
$$

*Proof.* Expand the square of the sum: it contains each pair twice and the diagonal once. $\square$ The cost falls from $O(n^2k)$ to $O(nk)$.

```python
import torch
torch.manual_seed(0)
x, V = torch.randn(5, 30, dtype=torch.float64), torch.randn(30, 8, dtype=torch.float64)        # 5 cases, 30 columns, 8 factors
slow = sum((V[i] @ V[j]) * x[:, i] * x[:, j] for i in range(30) for j in range(i + 1, 30))
fast = 0.5 * ((x @ V) ** 2 - (x ** 2) @ (V ** 2)).sum(1)
print("largest difference:", (slow - fast).abs().max().item())
```

Matrix factorisation is the special case with two one-hot groups. **DeepFM** adds an ordinary network on the same embeddings. It was the standard for click prediction for years.

---

## 34.6 From a million items to ten

A real system can't compute a large model for a million items while the page loads. It works in stages:

1. **Retrieval.** Two separate towers give a vector for the user and one for each item. The item vectors are computed in advance. At the time of the request only a nearest-neighbour search is needed (FAISS, HNSW): some hundred candidates in a few milliseconds. The towers may not mix user and item before the final product, or this trick is lost.
2. **Ranking.** A larger model looks at each candidate with all the information.
3. **Rules.** Variety, stock, protection of minors.

**Sequences.** The last ten clicks say more than an average over years. Treat the clicks as a sentence and predict the next one with a causal transformer (SASRec). It's the language model of [Chapter 16](16-language-models.md) with items instead of words.

**The loop.** The system learns from clicks on what it showed itself. Whatever it never shows is never clicked and never learned. Therefore show a small random part, and record with which probability each item was shown.

---

## 34.7 Exercises with full solutions

**Exercise 34.1 ★ (An embedding is a matrix).** Show with four lines that `nn.Embedding` and a linear layer without bias on one-hot vectors are the same, and explain why the embedding is still necessary.

??? success "Solution"

    ```python
    import torch
    from torch import nn
    emb = nn.Embedding(1000, 16)
    i = torch.tensor([3, 999, 3])
    one_hot = nn.functional.one_hot(i, 1000).float()
    print(torch.equal(emb(i), one_hot @ emb.weight))
    ```

    The result is identical. But the one-hot product touches all 1000 rows for each input, and the lookup only one. For a million items this decides whether it's possible at all. The *gradient* is sparse as well: with `sparse=True` only the rows that occur are updated (use `torch.optim.SparseAdam`).

**Exercise 34.2 ★★ (Cold start).** A new item has no clicks, so its vector is noise. Change the model so that it can say something about new items.

??? success "Solution"

    Compute the item vector from its *properties*: $\mathbf q_i=g(\text{category, text, price})$, plus a free vector for each item. During training set the free vector to 0 with a probability of 10 %, as in dropout. Then $g$ has to carry the meaning on its own, and for a new item one uses $g$ alone. For new *users* the same holds: ask for three favourites, or start with what is popular in the region.

**Exercise 34.3 ★★ (NDCG by hand).** A list of five recommendations contains hits at the ranks 2 and 5, and there are two relevant items altogether. Calculate the NDCG at 5.

??? success "Solution"

    $\mathrm{DCG}=\frac1{\log_2 3}+\frac1{\log_2 6}=0.631+0.387=1.018$. The best possible list has the hits at the ranks 1 and 2: $\mathrm{IDCG}=1+0.631=1.631$. So $\mathrm{NDCG}=0.624$.

**Exercise 34.4 ★★★ (Why the correction works).** Show that the in-batch softmax without the correction learns $s_{ui}=\log\frac{p(i\mid u)}{q_i}+c_u$, and with it $\log p(i\mid u)+c_u$.

??? success "Solution"

    In a batch there is one positive, drawn from $p(\cdot\mid u)$, and there are $B-1$ negatives from $q$. The best classifier answers with the posterior probability that candidate $k$ is the positive one. By Bayes this is proportional to $p(i_k\mid u)\prod_{l\ne k}q_{i_l}\propto\frac{p(i_k\mid u)}{q_{i_k}}$. A softmax with the scores $s$ reaches exactly this if $s_{ui}=\log\frac{p(i\mid u)}{q_i}+c_u$ (compare [Chapter 21](21-self-supervised-finetuning.md)). If the loss uses $s-\log q$ instead, then $s-\log q=\log p-\log q+c_u$, hence $s=\log p(i\mid u)+c_u$. For recommending "the most probable click" the second one is what we want. The first one ranks by *surprise*: it's useful for finding niche items.

---

## 34.8 Projects

!!! example "Project 34.1 — Recommending experiments"
    Treat materials as "users", properties as "items" and measured values as ratings. Factorise the table, fill the gaps, and compare with a model that knows the composition. When does the table alone suffice?

!!! example "Project 34.2 — A fair fight on tables"
    Take ten public tables with 1,000 to 100,000 rows. Compare boosted trees, the network of section 34.1 and a linear model, each with the *same* number of tuning trials. Report the average rank with a statistical test.

---

## 34.9 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Foundation models for tables | Transformers trained on synthetic tables that learn in context | ICML, NeurIPS, Nature |
| Generative retrieval | Items as short codes that a language model writes | RecSys, KDD, SIGIR |
| Long-term benefit instead of clicks | Causal models, bandits, reinforcement learning with logged data | RecSys, WWW |

---

## 34.10 Summary

* Categories get embeddings, numbers get scaling and, if necessary, periodic features.
* Boosted trees are the baseline on tables.
* Matrix factorisation: biases first, few factors, and a penalty on the rows that occur.
* Learn an order from clicks. Correct in-batch negatives by $-\log q$.
* Two towers for retrieval, a larger model for ranking.

**Further reading:** Y. Koren, R. Bell, C. Volinsky, "Matrix Factorization Techniques for Recommender Systems", *Computer* 42 (2009). S. Rendle, "Factorization Machines", ICDM 2010. Y. Gorishniy, I. Rubachev, A. Babenko, "On Embeddings for Numerical Features in Tabular Deep Learning", NeurIPS 2022. L. Grinsztajn, E. Oyallon, G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?", NeurIPS 2022.
