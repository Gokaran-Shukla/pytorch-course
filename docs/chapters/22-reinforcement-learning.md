# Chapter 22 — Reinforcement learning in PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Formulate a control problem as a Markov decision process and compute exact value functions with tensor linear algebra (policy evaluation, value iteration).
    2. Write your own batched environments in pure PyTorch with a clean `reset`/`step` API, including the difference between *termination* and *truncation*.
    3. Build stochastic policies with `torch.distributions` (categorical, Gaussian, squashed Gaussian, masked actions) and use `log_prob`, `entropy`, `sample` and `rsample` correctly.
    4. Derive the policy-gradient theorem and implement REINFORCE with reward-to-go and baselines.
    5. Implement tabular Q-learning and DQN (replay buffer, target network, Huber loss, Double DQN) and explain why each ingredient is needed.
    6. Implement advantage actor-critic with $n$-step returns and generalized advantage estimation (GAE), then Proximal Policy Optimization (PPO) for discrete and continuous actions.
    7. Debug RL code systematically: seeds, observation normalization, bootstrapping at time limits, detached targets, evaluation protocols.

**Prerequisites:** [Chapter 4](04-autograd-basics.md) (autograd), [Chapter 7](07-nn-module.md) (modules), [Chapter 8](08-losses-optimizers.md) (losses and optimizers), [Chapter 10](10-training-loop.md) (training loops). Probability at the level of expectations and the log-derivative trick.

---

Reinforcement learning (RL) is the part of machine learning where the data are *not* given to you: an agent produces them by acting. The agent observes a state, picks an action, the environment answers with a reward and a next state, and the goal is to choose actions that maximize the long-run sum of rewards. Everything that makes supervised learning comfortable — a fixed dataset, i.i.d. samples, a loss whose gradient points in a useful direction — is gone. The data distribution moves whenever the policy moves, the "labels" (returns) are noisy estimates built from the agent's own predictions, and a single wrong sign in a bootstrapped target can silently ruin training.

PyTorch is a natural tool for RL because every RL algorithm reduces to three operations we already know: (1) evaluate a network on a batch of observations, (2) build a scalar surrogate loss whose gradient is the quantity the theory asks for, and (3) call `backward()` and an optimizer. The craft lies in building that surrogate correctly. In this chapter we write everything ourselves — environments, buffers, advantage estimators, the training loops — so that no library hides the mechanics. We do not use `gym`/`gymnasium`; instead we write small environments in pure PyTorch, batched across many copies, which is also how modern high-throughput RL (GPU-simulated environments) works.

## 22.1 Markov decision processes and exact solutions with tensors

### 22.1.1 The formal setting

A (finite, discounted) **Markov decision process** (MDP) is a tuple $(\mathcal S,\mathcal A,P,r,\gamma)$:

- $\mathcal S$ — states, $\mathcal A$ — actions;
- $P(s'\mid s,a)$ — transition probabilities;
- $r(s,a)$ — expected immediate reward;
- $\gamma\in[0,1)$ — discount factor (or $\gamma=1$ for episodic tasks that are guaranteed to end).

A **policy** $\pi(a\mid s)$ is a probability distribution over actions for each state. Running a policy generates a trajectory $\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\dots)$. The **return** from time $t$ is

$$
G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k}=r_t+\gamma G_{t+1}.
$$

The recursion $G_t=r_t+\gamma G_{t+1}$ is the single most used identity in this chapter; it is how we compute returns backwards in time.

Two value functions summarize "how good" a state or state-action pair is under $\pi$:

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a],
$$

and they satisfy the **Bellman expectation equations**

$$
V^\pi(s)=\sum_a\pi(a\mid s)\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big],\qquad
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_{a'}\pi(a'\mid s')Q^\pi(s',a').
$$

The **advantage** $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ measures how much better action $a$ is than the policy's average action; it is the quantity actor-critic methods estimate.

The **optimal** value functions satisfy the **Bellman optimality equations**

$$
V^*(s)=\max_a\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^*(s')\Big],\qquad
Q^*(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q^*(s',a'),
$$

and any policy that is greedy with respect to $Q^*$ is optimal.

### 22.1.2 Policy evaluation is a linear solve

For a fixed policy, define the state-to-state matrix $P_\pi[s,s']=\sum_a\pi(a\mid s)P(s'\mid s,a)$ and reward vector $r_\pi[s]=\sum_a\pi(a\mid s)r(s,a)$. The Bellman expectation equation becomes the linear system

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi\quad\Longrightarrow\quad (I-\gamma P_\pi)V^\pi=r_\pi .
$$

For $\gamma<1$ the matrix $I-\gamma P_\pi$ is invertible because $P_\pi$ is stochastic (spectral radius 1). For episodic tasks with $\gamma=1$ we remove terminal states and solve on the transient states only; the restricted matrix is then invertible as long as every policy eventually terminates. In PyTorch this is one call to `torch.linalg.solve` ([Chapter 6](06-numerics-linalg.md)).

We use the classic 4×4 gridworld of Sutton and Barto (Example 4.1): states 0 and 15 are terminal, every move costs $-1$, moves off the grid leave the state unchanged, and the policy is uniformly random. The known answer has $V(1)=-14$ and $V(3)=-22$.

```python
import torch

torch.manual_seed(0)
n, S, A = 4, 16, 4                        # 4x4 grid, 16 states, 4 actions
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
terminal = torch.zeros(S, dtype=torch.bool)
terminal[[0, 15]] = True

P = torch.zeros(S, A, S, dtype=torch.float64)   # P[s, a, s']
R = torch.full((S, A), -1.0, dtype=torch.float64)
for s in range(S):
    r, c = divmod(s, n)
    for a, (dr, dc) in enumerate(moves):
        if terminal[s]:
            P[s, a, s] = 1.0
            R[s, a] = 0.0
            continue
        rr, cc = r + dr, c + dc
        if not (0 <= rr < n and 0 <= cc < n):   # bump into the wall
            rr, cc = r, c
        P[s, a, rr * n + cc] = 1.0

pi = torch.full((S, A), 0.25, dtype=torch.float64)   # uniform random policy
P_pi = torch.einsum("sa,sat->st", pi, P)
r_pi = (pi * R).sum(1)

# gamma = 1: solve on the transient (non-terminal) states only
T = ~terminal
V = torch.zeros(S, dtype=torch.float64)
I = torch.eye(int(T.sum()), dtype=torch.float64)
V[T] = torch.linalg.solve(I - P_pi[T][:, T], r_pi[T])
print(V.view(4, 4).round())

# value iteration for the optimal values
Vs = torch.zeros(S, dtype=torch.float64)
for k in range(100):
    Q = R + torch.einsum("sat,t->sa", P, Vs)
    V_new = Q.max(1).values
    if (V_new - Vs).abs().max() < 1e-12:
        break
    Vs = V_new
print("value iteration converged after", k, "sweeps")
print(Vs.view(4, 4))
greedy = Q.argmax(1).view(4, 4)
print("greedy actions (0=up,1=right,2=down,3=left):\n", greedy)
```

**What you should see.** The random-policy values reproduce the textbook table exactly: `[[0,-14,-20,-22],[-14,-18,-20,-20],[-20,-20,-18,-14],[-22,-20,-14,0]]`. Value iteration converges after 3 sweeps (the longest shortest path is 3 moves) to $V^*(s)=-(\text{distance to the nearest corner})$, e.g. $-3$ in the two far corners, and the greedy action map points every state towards its nearest terminal corner (`argmax` breaks ties by taking the first maximal action, which is why the row 0, column 0 entry is "up" even though that state is terminal).

This tiny example contains the whole theory: policy evaluation is a linear solve, policy *improvement* is an `argmax` over $Q$, and value iteration is the fixed-point iteration $V\leftarrow\max_a(R+\gamma PV)$, a $\gamma$-contraction in the max norm. Every deep RL algorithm in this chapter is an approximation of one of these steps when $P$ is unknown and $\mathcal S$ is too large to enumerate.

!!! warning "Pitfalls"
    - Forgetting to make terminal states absorbing with zero reward: then $V$ of a terminal state is not 0 and every neighbouring value is wrong.
    - Using `float32` for $\gamma$ close to 1: $I-\gamma P_\pi$ becomes nearly singular and the solve loses digits; use `float64` for exact planning.
    - Using `torch.inverse` instead of `torch.linalg.solve`: slower and less accurate ([Chapter 6](06-numerics-linalg.md)).

### 22.1.3 The three axes of RL algorithms

When $P$ and $r$ are unknown we must learn from samples. Algorithms differ along three axes, and it pays to classify every method you meet:

| Axis | Options | Examples in this chapter |
|---|---|---|
| What is learned | value function ($V$ or $Q$), policy, or both | DQN (value), REINFORCE (policy), A2C/PPO (both) |
| Where data come from | on-policy (data from the current policy) vs off-policy (any behaviour policy, e.g. a replay buffer) | REINFORCE, A2C, PPO are on-policy; Q-learning, DQN are off-policy |
| How targets are built | Monte Carlo (full returns, unbiased, high variance) vs bootstrapping (use own estimates, biased, low variance) | REINFORCE uses MC; TD/DQN/A2C bootstrap; GAE interpolates |

The "deadly triad" (Sutton and Barto, ch. 11) warns that **function approximation + bootstrapping + off-policy data** together can diverge. DQN contains all three, which is exactly why it needs a target network and a replay buffer to be stable.

## 22.2 Writing environments without gym

### 22.2.1 The interface

We adopt the modern convention (also used by Gymnasium) for a single environment:

- `reset(seed=None) -> obs`
- `step(action) -> obs, reward, terminated, truncated, info`

**Terminated** means the MDP reached a true terminal state (the pole fell, the episode's goal was achieved): the future return is zero. **Truncated** means we stopped for an external reason, usually a time limit: the state is *not* terminal and the true future return is not zero. Conflating the two is one of the most common bugs in RL code; section 22.9 shows the bias it causes.

### 22.2.2 Batched environments in pure PyTorch

Deep RL is data hungry, and stepping one Python environment at a time is dominated by interpreter overhead. If the dynamics are simple we can write them as tensor operations over a batch of $N$ independent copies. One call to `step` then advances all copies at once — the same idea that lets GPU simulators run thousands of environments in parallel. Two design rules make a batched environment easy to use:

1. **Auto-reset.** When copy $i$ finishes, it is reset immediately inside `step`, so the returned observation for copy $i$ is already the first observation of its next episode. Because the learner may need the *last* observation of the finished episode (to bootstrap truncated episodes), we also return it as `final_obs`.
2. **Own random generator.** The environment owns a `torch.Generator`, so environment randomness is reproducible and independent of the network's random stream.

Below is CartPole (Barto, Sutton and Anderson, 1983): a cart moves on a track and must keep a pole upright by pushing left or right with a fixed force. The equations of motion for pole angle $\theta$ and cart position $x$ are

$$
\ddot\theta=\frac{g\sin\theta-\cos\theta\,\dfrac{F+m_p l\dot\theta^2\sin\theta}{m_c+m_p}}{l\left(\dfrac43-\dfrac{m_p\cos^2\theta}{m_c+m_p}\right)},\qquad
\ddot x=\frac{F+m_p l\dot\theta^2\sin\theta}{m_c+m_p}-\frac{m_p l\ddot\theta\cos\theta}{m_c+m_p},
$$

integrated with explicit Euler and $\Delta t=0.02$ s. The reward is $+1$ per step; the episode terminates when $|x|>2.4$ or $|\theta|>12^\circ$, and is truncated after 200 steps.

```python
import math
import torch


class VecCartPole:
    """N independent CartPoles stepped together with tensor ops."""

    def __init__(self, n, max_steps=200, seed=0):
        self.n, self.max_steps = n, max_steps
        self.g = torch.Generator().manual_seed(seed)
        self.gravity, self.mc, self.mp, self.l = 9.8, 1.0, 0.1, 0.5
        self.fmag, self.dt = 10.0, 0.02
        self.state = torch.zeros(n, 4)
        self.t = torch.zeros(n, dtype=torch.long)
        self.reset_idx(torch.ones(n, dtype=torch.bool))

    def reset_idx(self, mask):
        k = int(mask.sum())
        if k:
            self.state[mask] = (torch.rand(k, 4, generator=self.g) - 0.5) * 0.1
            self.t[mask] = 0

    def reset(self):
        self.reset_idx(torch.ones(self.n, dtype=torch.bool))
        return self.state.clone()

    def step(self, action):
        x, xd, th, thd = self.state.unbind(1)
        force = (action.float() * 2 - 1) * self.fmag        # 0 -> push left, 1 -> push right
        ct, st = torch.cos(th), torch.sin(th)
        total, pml = self.mc + self.mp, self.mp * self.l
        tmp = (force + pml * thd**2 * st) / total
        thacc = (self.gravity * st - ct * tmp) / (self.l * (4 / 3 - self.mp * ct**2 / total))
        xacc = tmp - pml * thacc * ct / total
        x, xd = x + self.dt * xd, xd + self.dt * xacc
        th, thd = th + self.dt * thd, thd + self.dt * thacc
        self.state = torch.stack([x, xd, th, thd], 1)
        self.t += 1
        terminated = (x.abs() > 2.4) | (th.abs() > 12 * math.pi / 180)
        truncated = (self.t >= self.max_steps) & ~terminated
        reward = torch.ones(self.n)
        final_obs = self.state.clone()
        self.reset_idx(terminated | truncated)              # auto-reset finished copies
        return self.state.clone(), reward, terminated, truncated, final_obs


# Sanity checks: a random policy and two hand-written controllers
def rollout_lengths(policy, n=1000, seed=0):
    env = VecCartPole(n, seed=seed)
    obs = env.reset()
    alive = torch.ones(n, dtype=torch.bool)
    length = torch.zeros(n)
    for _ in range(env.max_steps):
        obs, r, term, trunc, _ = env.step(policy(obs))
        length += alive.float()
        alive &= ~(term | trunc)
        if not alive.any():
            break
    return length


g = torch.Generator().manual_seed(1)
random_policy = lambda o: torch.randint(0, 2, (o.shape[0],), generator=g)
angle_policy = lambda o: (o[:, 2] > 0).long()                  # push towards the lean
pd_policy = lambda o: (o[:, 2] + 0.5 * o[:, 3] > 0).long()       # angle + angular velocity
for name, p in [("random", random_policy), ("angle", angle_policy), ("PD", pd_policy)]:
    L = rollout_lengths(p)
    print(f"{name:6s} mean length {L.mean():6.1f}  min {L.min():5.0f}  max {L.max():5.0f}")
```

**What you should see.** On 1000 copies: the random policy survives `22.2` steps on average (min 8, max 125), the "push towards the lean" rule only `42.6`, and the PD rule $\mathbb 1[\theta+0.5\dot\theta>0]$ survives all 200 steps in every copy.

Two lessons hide in these numbers. First, *always* establish baselines before training: a random agent and a hand-written controller bracket the score you should expect. Second, CartPole is "easy" because a simple linear rule on $(\theta,\dot\theta)$ almost solves it; any deep RL agent that fails to beat the PD rule has a bug.

!!! warning "Pitfalls"
    - Returning the post-reset observation as if it were the successor of the last action: the transition $(s,a,r,s')$ must use `final_obs` for $s'$.
    - Sharing the global RNG between environment and network: changing the network then changes the environment's random starts, and comparisons between runs become meaningless.
    - Writing per-environment Python loops inside `step`: the whole point of batching is to replace them with masked tensor operations (`state[mask] = ...`).

### 22.2.3 A second environment: Catch

For value-based methods we use *Catch* (from the bsuite benchmark of Osband et al., 2020): a ball falls from a random column at the top of a $7\times5$ board; the agent moves a paddle in the bottom row left, stay or right; reward $+1$ if it catches the ball and $-1$ otherwise. Episodes last exactly 6 steps, the observation is the flattened board image, and the optimal policy catches every ball. Because the optimum is known (catch rate 1.0), it is a perfect unit test for a DQN implementation.

```python
import torch


class VecCatch:
    def __init__(self, n, rows=7, cols=5, seed=0):
        self.n, self.rows, self.cols = n, rows, cols
        self.g = torch.Generator().manual_seed(seed)
        self.ball = torch.zeros(n, 2, dtype=torch.long)   # (row, col)
        self.pad = torch.zeros(n, dtype=torch.long)
        self.reset_idx(torch.ones(n, dtype=torch.bool))

    def reset_idx(self, m):
        k = int(m.sum())
        self.ball[m, 0] = 0
        self.ball[m, 1] = torch.randint(0, self.cols, (k,), generator=self.g)
        self.pad[m] = self.cols // 2

    def obs(self):
        b = torch.zeros(self.n, self.rows, self.cols)
        i = torch.arange(self.n)
        b[i, self.ball[:, 0], self.ball[:, 1]] = 1.0
        b[i, self.rows - 1, self.pad] = 1.0
        return b.flatten(1)

    def reset(self):
        self.reset_idx(torch.ones(self.n, dtype=torch.bool))
        return self.obs()

    def step(self, a):                         # a in {0: left, 1: stay, 2: right}
        self.pad = (self.pad + a - 1).clamp(0, self.cols - 1)
        self.ball[:, 0] += 1
        done = self.ball[:, 0] == self.rows - 1
        r = torch.where(done, torch.where(self.pad == self.ball[:, 1], 1.0, -1.0), 0.0)
        final = self.obs()
        self.reset_idx(done)
        return self.obs(), r, done, final


env = VecCatch(4, seed=0)
o = env.reset()
print(o.shape)
print(o[0].view(7, 5))
# a random policy catches about 1 ball in 5 + luck; measure it
env = VecCatch(10000, seed=1)
env.reset()
g = torch.Generator().manual_seed(0)
for _ in range(6):
    _, r, done, _ = env.step(torch.randint(0, 3, (10000,), generator=g))
print("all done after 6 steps:", bool(done.all()), " random catch rate:", (r > 0).float().mean().item())
```

**What you should see.** The observation has shape `(4, 35)`; the board of copy 0 shows the ball in the top row (column 3) and the paddle in the middle of the bottom row. After exactly 6 steps every copy is done, and the random policy catches about `0.20` of the balls.

## 22.3 Policies as modules: `torch.distributions`

A stochastic policy is a neural network that outputs the *parameters* of a distribution, plus a distribution object that knows how to sample and how to score samples. `torch.distributions` provides both halves and, crucially, makes `log_prob` and `entropy` differentiable with respect to those parameters.

### 22.3.1 Discrete actions: `Categorical`

For $K$ actions the network outputs logits $z\in\mathbb R^K$ and $\pi(a\mid s)=\mathrm{softmax}(z)_a$. Always pass `logits=`, not `probs=`: the log-probabilities are then computed with a stable `log_softmax` internally.

```python
import torch
from torch.distributions import Categorical

torch.manual_seed(0)
logits = torch.tensor([[2.0, 0.5, -1.0], [0.0, 0.0, 0.0]], requires_grad=True)
d = Categorical(logits=logits)
a = d.sample()                       # shape (2,), dtype int64; NOT differentiable
print("sample:", a, a.dtype)
print("probs:", d.probs.detach())
print("log_prob:", d.log_prob(a).detach())
print("entropy:", d.entropy().detach(), " max entropy log(3) =", torch.log(torch.tensor(3.0)).item())

# score-function gradient: d/dz log softmax(z)_a = onehot(a) - softmax(z)
d.log_prob(torch.tensor([0, 2])).sum().backward()
print("grad of log_prob:", logits.grad)

# batch_shape vs event_shape
print("batch_shape", d.batch_shape, "event_shape", d.event_shape)
```

**What you should see.** With seed 0 the samples are `tensor([0, 1])` (dtype `torch.int64`), the first row's probabilities are `[0.7856, 0.1753, 0.0391]` and its entropy `0.6216`, while the uniform second row has entropy `1.0986` $=\log 3$, the maximum. `batch_shape` is `(2,)` and `event_shape` is `()`: each row is one categorical variable. The gradient rows are exactly $\mathbf e_a-\mathrm{softmax}(z)$: for the first row $[1-0.7856,\,-0.1753,\,-0.0391]$, and for the second (uniform) row $[-1/3,-1/3,2/3]$. This "push up the chosen action, push down the others in proportion to their probability" vector is the atom of every policy-gradient update.

### 22.3.2 Action masking

Many environments forbid some actions in some states (illegal moves in board games, unavailable resources). The clean way is to set the logits of illegal actions to a very negative number *before* building the distribution, so their probability is exactly zero and the gradient never pushes them.

```python
import torch
from torch.distributions import Categorical

logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
legal = torch.tensor([[True, True, False, False]])
masked = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
d = Categorical(logits=masked)
print("probs:", d.probs.detach())
print("entropy:", d.entropy().item(), " (at most log 2 =", torch.log(torch.tensor(2.0)).item(), ")")
d.log_prob(torch.tensor([1])).backward()
print("grad:", logits.grad)
```

**What you should see.** The two illegal actions get probability exactly `0.0000`; the legal pair gets `[0.2689, 0.7311]` (a softmax of logits 1 and 2), the entropy is `0.5822` (below the two-action maximum $\log2=0.6931$), and the gradient with respect to the masked logits is exactly zero. Using `-inf` instead of `finfo.min` also gives zero probability but can produce `nan` in `entropy()` (from $0\cdot(-\infty)$) in some versions and in hand-written code; `finfo.min` avoids that.

### 22.3.3 Continuous actions: `Normal`, `Independent`, and squashing

For continuous actions the standard choice is a diagonal Gaussian $\pi(a\mid s)=\mathcal N(\mu_\theta(s),\mathrm{diag}\,\sigma^2)$, with $\log\sigma$ either a state-independent `nn.Parameter` (PPO's default) or a second network head. For an action vector of dimension $d$ we want **one** log-probability per sample, the sum over dimensions. Either sum manually (`.log_prob(a).sum(-1)`) or wrap with `Independent(Normal(mu, std), 1)`, which moves the last dimension from `batch_shape` to `event_shape`.

Real actuators have bounds. Clipping the sampled action changes the *executed* action but not the log-probability, which biases the gradient when much mass lies outside the bounds. A principled alternative (used by SAC, Haarnoja et al. 2018) is to **squash**: $a=\tanh(u)$ with $u\sim\mathcal N(\mu,\sigma^2)$. The change-of-variables formula gives

$$
\log\pi(a\mid s)=\log\mathcal N(u;\mu,\sigma^2)-\sum_{i=1}^{d}\log\big(1-\tanh^2u_i\big),
$$

and the numerically stable form of the correction is $\log(1-\tanh^2u)=2\big(\log2-u-\mathrm{softplus}(-2u)\big)$.

```python
import math
import torch
import torch.nn.functional as F
from torch.distributions import Normal, Independent, TransformedDistribution
from torch.distributions.transforms import TanhTransform

torch.manual_seed(0)
mu = torch.zeros(5, 2)
std = torch.full((5, 2), 0.5)
d = Independent(Normal(mu, std), 1)
a = d.sample()
print("batch_shape", d.batch_shape, "event_shape", d.event_shape, "log_prob shape", d.log_prob(a).shape)
print("same as summing:", torch.allclose(d.log_prob(a), Normal(mu, std).log_prob(a).sum(-1)))

# tanh-squashed Gaussian, two ways
base = Normal(torch.tensor([0.3]), torch.tensor([0.8]))
sq = TransformedDistribution(base, [TanhTransform(cache_size=1)])
u = base.sample((4,))
a = torch.tanh(u)
manual = base.log_prob(u) - 2 * (math.log(2) - u - F.softplus(-2 * u))
print("library :", sq.log_prob(a).squeeze())
print("manual  :", manual.squeeze())

# rsample: reparameterized sample, gradients flow into mu and std
mu = torch.tensor([0.0], requires_grad=True)
s = Normal(mu, 1.0).rsample((10000,))
(s ** 2).mean().backward()           # d/dmu E[(mu+eps)^2] = 2 mu = 0
print("pathwise grad wrt mu:", mu.grad.item())
try:
    Categorical = torch.distributions.Categorical
    Categorical(logits=torch.zeros(3)).rsample()
except NotImplementedError as e:
    print("Categorical has no rsample:", type(e).__name__)
```

**What you should see.** `Independent(..., 1)` has `batch_shape (5,)`, `event_shape (2,)` and one log-probability per row, identical to summing the per-dimension terms. The library `TanhTransform` and the manual formula agree to 4 decimals (`[-0.8425, -0.5200, -0.9178, -0.1465]`). The pathwise gradient of $\mathbb E[(\mu+\varepsilon)^2]$ at $\mu=0$ is `-0.0419`, a Monte Carlo estimate of the exact value 0 from 10,000 samples. `Categorical` raises `NotImplementedError` for `rsample`: discrete samples cannot be reparameterized.

`sample()` vs `rsample()` is the distinction between the two gradient estimators of $\nabla_\theta\mathbb E_{x\sim p_\theta}[f(x)]$:

- **Score function** (REINFORCE, likelihood ratio): $\mathbb E[f(x)\nabla_\theta\log p_\theta(x)]$. Needs only `log_prob`; works for discrete $x$ and non-differentiable $f$ (the environment!). High variance.
- **Pathwise** (reparameterization): write $x=g_\theta(\varepsilon)$ and use $\mathbb E[\nabla_\theta f(g_\theta(\varepsilon))]$. Needs a differentiable $f$ — available when $f$ is a learned critic $Q_\phi(s,a)$ (DDPG, SAC) but not when $f$ is the environment's reward.

Policy-gradient methods in this chapter use the score function because the environment is not differentiable. ([Chapter 29](29-quantum-differentiable-physics.md) shows what becomes possible when the simulator *is* differentiable.)

!!! warning "Pitfalls"
    - Building `Categorical(probs=softmax(z))` and taking logs of tiny probabilities: use `logits=`.
    - Forgetting `.sum(-1)` on a multi-dimensional Gaussian `log_prob`: the PPO ratio then becomes a per-dimension ratio and the clipping acts on the wrong quantity.
    - Calling `.rsample()` and then also using the score-function term: you double count the gradient.
    - Clipping actions *before* storing them: store the raw sample (whose `log_prob` you computed) and clip only what you send to the environment.

## 22.4 Policy gradients and REINFORCE

### 22.4.1 The policy-gradient theorem, derived

Let $J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$ with $R(\tau)=\sum_t\gamma^tr_t$. The trajectory density factorizes as

$$
p_\theta(\tau)=\rho_0(s_0)\prod_{t}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
$$

1. **Log-derivative trick.** $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$, hence $\nabla_\theta J=\mathbb E_\tau[R(\tau)\nabla_\theta\log p_\theta(\tau)]$.
2. **The dynamics drop out.** $\log p_\theta(\tau)=\log\rho_0+\sum_t\log\pi_\theta(a_t\mid s_t)+\sum_t\log P(\cdot)$, and only the middle sum depends on $\theta$. So $\nabla_\theta J=\mathbb E_\tau\big[R(\tau)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]$ — we never need a model of the environment.
3. **Causality (reward-to-go).** The action at time $t$ cannot affect rewards earlier than $t$. Terms $\mathbb E[r_{t'}\nabla\log\pi(a_t\mid s_t)]$ with $t'<t$ vanish because, conditional on the past, $\mathbb E_{a_t\sim\pi}[\nabla\log\pi(a_t\mid s_t)]=\nabla\sum_a\pi(a\mid s_t)=\nabla1=0$. Replacing $R(\tau)$ by $G_t$ removes those zero-mean noise terms:

$$
\nabla_\theta J=\mathbb E\Big[\sum_t\gamma^t\,G_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big].
$$

(In practice almost every implementation drops the leading $\gamma^t$; the resulting direction is not exactly the gradient of the discounted objective but works better. Thomas, 2014, and Nota and Thomas, 2020, analyze this.)

4. **Baselines.** For any function $b(s_t)$ that does not depend on $a_t$, $\mathbb E_{a_t}[b(s_t)\nabla\log\pi(a_t\mid s_t)]=0$ by the same argument. Subtracting a baseline therefore leaves the gradient unbiased but can reduce its variance enormously. The best simple choice is $b(s)\approx V^\pi(s)$, which turns $G_t-b(s_t)$ into an estimate of the advantage.

To turn the estimator into PyTorch code we build a **surrogate loss** whose gradient is the estimator:

$$
\mathcal L(\theta)=-\frac1N\sum_{i,t}\log\pi_\theta(a^i_t\mid s^i_t)\,\hat A^i_t,
$$

where $\hat A^i_t$ is treated as a constant (computed under `no_grad` or `.detach()`-ed). The value of $\mathcal L$ is meaningless — it is not a performance measure and can go up while the policy improves — only its gradient matters.

### 22.4.2 Checking the estimator on a problem with a known gradient

A three-armed bandit with rewards $r=(1,2,3)$ and a softmax policy has $J(\theta)=\sum_a\mathrm{softmax}(\theta)_ar_a$, whose exact gradient autograd computes for us. We compare it with the score-function estimate, with and without a baseline, and measure the variance of the per-sample estimates.

```python
import torch
from torch.distributions import Categorical

torch.manual_seed(0)
r = torch.tensor([1.0, 2.0, 3.0])
theta = torch.tensor([0.5, 0.0, -0.5], requires_grad=True)

# exact gradient of J = sum_a softmax(theta)_a r_a
J = (torch.softmax(theta, 0) * r).sum()
(exact,) = torch.autograd.grad(J, theta)
print("J =", round(J.item(), 4), " exact grad:", exact)

N = 20000
d = Categorical(logits=theta)
a = d.sample((N,))
logp = d.log_prob(a)                                    # (N,)
# per-sample gradients of log pi(a) are onehot(a) - softmax(theta)
score = torch.nn.functional.one_hot(a, 3).float() - torch.softmax(theta, 0).detach()
for name, b in [("no baseline", 0.0), ("baseline = J", J.item())]:
    g = (r[a] - b)[:, None] * score                     # per-sample estimates
    print(f"{name:13s} mean {g.mean(0)}  total variance {g.var(0).sum():.3f}")

# the same estimate via a surrogate loss and backward()
surrogate = -(logp * (r[a] - J.item())).mean()
surrogate.backward()
print("surrogate gradient (negated):", -theta.grad)
```

**What you should see.** $J=1.6798$ and the exact gradient is `[-0.3443, 0.0984, 0.2460]` (the gradient moves probability towards the best arm). Both Monte Carlo estimates are unbiased — `[-0.3565, 0.1000, 0.2565]` without a baseline and `[-0.3453, 0.0958, 0.2495]` with $b=J$ — but the total per-sample variance drops from `2.676` to `0.256`, a factor of about 10. With 20,000 samples both look accurate; with the handful of episodes a real RL batch contains, that factor decides whether learning works. The surrogate-loss route gives exactly the same numbers as the baseline estimator, which confirms the surrogate's gradient is the estimator we derived.

### 22.4.3 Computing returns: loops, masks and vectorization

With a batch of $N$ environments and rollouts of length $T$ stored as tensors of shape `(T, N)`, the backward recursion $G_t=r_t+\gamma(1-d_t)G_{t+1}$ (with $d_t=1$ if the episode ended at step $t$) handles episode boundaries inside the rollout. A Python loop over $T$ is fine — $T$ is small and each iteration is a vectorized operation over $N$. For a single episode without boundaries there is also a closed form, $G=Mr$ with the upper-triangular matrix $M_{tk}=\gamma^{k-t}$ for $k\ge t$.

```python
import torch

torch.manual_seed(0)
T, N, gamma = 6, 3, 0.9
r = torch.randint(0, 3, (T, N)).float()
done = torch.zeros(T, N)
done[2, 0] = 1.0          # env 0: an episode ends at t=2, a new one starts at t=3
done[5, :] = 1.0          # every env ends at the last step

def discounted_returns(r, done, gamma, bootstrap=None):
    G = torch.zeros_like(r)
    run = torch.zeros(r.shape[1]) if bootstrap is None else bootstrap
    for t in reversed(range(r.shape[0])):
        run = r[t] + gamma * (1.0 - done[t]) * run
        G[t] = run
    return G

G = discounted_returns(r, done, gamma)
print("rewards env 0:", r[:, 0].tolist())
print("returns env 0:", [round(x, 3) for x in G[:, 0].tolist()])

# closed form for env 1 (no boundary inside the rollout)
t = torch.arange(T)
M = torch.triu(gamma ** (t[None, :] - t[:, None]).clamp(min=0).float())
print("matrix form matches loop for env 1:", torch.allclose(M @ r[:, 1], G[:, 1]))
```

**What you should see.** For environment 0 the rewards `[2, 0, 1, 0, 0, 2]` give returns `[2.81, 0.9, 1.0, 1.62, 1.8, 2.0]`, and the matrix form agrees with the loop for environment 1 (`True`). Notice that $G_2$ for environment 0 equals $r_2$ alone: the `(1 - done)` factor cuts the sum at the episode boundary, so rewards of the *next* episode do not leak into the previous one.

### 22.4.4 REINFORCE on CartPole

The algorithm: (1) run the current policy for one episode in each of $N$ environments; (2) compute reward-to-go returns; (3) subtract a baseline; (4) take one gradient step on the surrogate loss; (5) discard the data (on-policy). We use the *time-dependent batch-average* baseline $b_t=\frac1N\sum_iG^i_t$, which is simple and effective, and normalize advantages to unit variance (a per-batch rescaling of the step size, standard in practice). Environments that have already finished are masked out with `alive`.

```python
import math
import time
import torch
import torch.nn as nn


class VecCartPole:  # same dynamics as section 22.2, compact
    def __init__(self, n, max_steps=200, seed=0):
        self.n, self.T = n, max_steps
        self.g = torch.Generator().manual_seed(seed)
        self.s = torch.zeros(n, 4); self.t = torch.zeros(n, dtype=torch.long)
        self.reset()
    def reset(self, m=None):
        m = torch.ones(self.n, dtype=torch.bool) if m is None else m
        self.s[m] = (torch.rand(int(m.sum()), 4, generator=self.g) - 0.5) * 0.1; self.t[m] = 0
        return self.s.clone()
    def step(self, a):
        x, xd, th, thd = self.s.unbind(1); f = (a.float() * 2 - 1) * 10.0
        ct, st = th.cos(), th.sin(); tmp = (f + 0.05 * thd**2 * st) / 1.1
        tha = (9.8 * st - ct * tmp) / (0.5 * (4 / 3 - 0.1 * ct**2 / 1.1)); xa = tmp - 0.05 * tha * ct / 1.1
        self.s = torch.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1); self.t += 1
        term = (self.s[:, 0].abs() > 2.4) | (self.s[:, 2].abs() > 12 * math.pi / 180)
        trunc = (self.t >= self.T) & ~term; fin = self.s.clone(); self.reset(term | trunc)
        return self.s.clone(), torch.ones(self.n), term, trunc, fin


torch.manual_seed(0)
torch.set_num_threads(1)
N, gamma = 16, 0.99
env = VecCartPole(N, seed=1)
policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
t0 = time.time()
for it in range(60):
    obs = env.reset()
    alive = torch.ones(N, dtype=torch.bool)
    logps, rews, masks = [], [], []
    for t in range(200):
        d = torch.distributions.Categorical(logits=policy(obs))
        a = d.sample()
        obs, r, term, trunc, _ = env.step(a)
        logps.append(d.log_prob(a)); rews.append(r * alive); masks.append(alive.clone())
        alive = alive & ~(term | trunc)
        if not alive.any():
            break
    R, M, LP = torch.stack(rews), torch.stack(masks).float(), torch.stack(logps)
    G = torch.zeros_like(R); run = torch.zeros(N)
    for t in reversed(range(len(R))):
        run = R[t] + gamma * run
        G[t] = run
    b = (G * M).sum(1, keepdim=True) / M.sum(1, keepdim=True).clamp(min=1)   # baseline b_t
    A = (G - b) * M
    A = A / (A[M.bool()].std() + 1e-8)
    loss = -(LP * A).sum() / M.sum()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 10 == 9:
        print(f"iteration {it + 1:3d}  mean episode length {M.sum(0).mean():6.1f}")
print(f"wall time {time.time() - t0:.1f} s")
```

**What you should see.** With seed 0 the mean episode length climbs from `60.0` after 10 iterations to `95.5`, `162.9`, `195.1`, `188.6` and finally the maximum `200.0` at iteration 60 — CartPole solved by REINFORCE in about a thousand episodes ($60\times16$), in roughly half a minute (`28.0 s` in our run). The wall time was measured on a small shared CPU and will differ on your machine.

!!! warning "Pitfalls"
    - Forgetting the mask: rewards collected *after* an environment's episode ended (the copy was auto-reset) leak into the return of the finished episode.
    - Letting gradients flow through the advantage: `A` must be a constant in the surrogate. Here it is, because `G` and `b` are built from rewards only; with a learned baseline you must `.detach()` it.
    - Averaging the loss over time steps with `.mean()` over padded entries: divide by the number of *valid* steps (`M.sum()`).
    - Interpreting the surrogate loss as a learning curve. Track episode returns instead.

## 22.5 Value-based methods: Q-learning and DQN

### 22.5.1 Temporal-difference learning and tabular Q-learning

Instead of waiting for the full return, **temporal-difference (TD)** methods bootstrap: they replace $G_t$ by the one-step target $r_t+\gamma V(s_{t+1})$. **Q-learning** (Watkins, 1989) applies this to the Bellman optimality equation:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha\Big[r+\gamma(1-d)\max_{a'}Q(s',a')-Q(s,a)\Big].
$$

It is **off-policy**: the target uses the greedy action $\max_{a'}$ regardless of which (exploratory) action the behaviour policy will take next. With a table, enough exploration and decaying step sizes it converges to $Q^*$. We check that on the gridworld of section 22.1, where $Q^*(s,a)=-1+V^*(s')$ is known.

```python
import torch

torch.manual_seed(0)
n, S, A = 4, 16, 4
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
def step(s, a):
    r_, c_ = divmod(s, n); dr, dc = moves[a]
    rr, cc = r_ + dr, c_ + dc
    if not (0 <= rr < n and 0 <= cc < n):
        rr, cc = r_, c_
    s2 = rr * n + cc
    return s2, -1.0, s2 in (0, 15)

Q = torch.zeros(S, A)
alpha, eps, gamma = 0.5, 0.2, 1.0
g = torch.Generator().manual_seed(0)
for episode in range(3000):
    s = int(torch.randint(1, 15, (1,), generator=g))       # random non-terminal start
    done = False
    while not done:
        if torch.rand(1, generator=g).item() < eps:
            a = int(torch.randint(0, A, (1,), generator=g))
        else:
            a = int(Q[s].argmax())
        s2, r, done = step(s, a)
        target = r + gamma * (0.0 if done else Q[s2].max().item())
        Q[s, a] += alpha * (target - Q[s, a])
        s = s2

V = Q.max(1).values
V[[0, 15]] = 0.0
print(V.view(4, 4))
```

**What you should see.** The greedy values of the learned table are exactly $V^*$: `[[0,-1,-2,-3],[-1,-2,-3,-2],[-2,-3,-2,-1],[-3,-2,-1,0]]`, identical to the value-iteration result of section 22.1, although Q-learning never saw $P$.

### 22.5.2 From tables to networks: DQN

DQN (Mnih et al., 2015) replaces the table with a network $Q_\phi(s,\cdot)$ that outputs one value per action, and minimizes the TD error

$$
\mathcal L(\phi)=\mathbb E_{(s,a,r,s',d)\sim\mathcal D}\Big[\ell\big(Q_\phi(s,a)-y\big)\Big],\qquad y=r+\gamma(1-d)\max_{a'}Q_{\bar\phi}(s',a'),
$$

with three ingredients that each fix a specific failure:

| Ingredient | Problem it fixes |
|---|---|
| **Replay buffer** $\mathcal D$ (sample random minibatches of past transitions) | consecutive transitions are strongly correlated; SGD assumes roughly i.i.d. data; also reuses each sample many times |
| **Target network** $\bar\phi$ (a copy of $\phi$ updated every $C$ steps, or by Polyak averaging $\bar\phi\leftarrow\tau\phi+(1-\tau)\bar\phi$) | the target $y$ moves with every update of $\phi$; chasing a moving target oscillates or diverges |
| **Huber loss** $\ell$ (`F.smooth_l1_loss`) | rare large TD errors give huge squared-loss gradients; Huber is quadratic near 0 and linear beyond |

The target $y$ must be computed under `torch.no_grad()`: we regress $Q_\phi$ *towards* $y$, we do not move $y$ towards $Q_\phi$ (that would be the "residual gradient" algorithm, which behaves differently and usually worse).

**Double DQN** (van Hasselt et al., 2016). The $\max$ over noisy estimates is biased upwards: $\mathbb E[\max_aX_a]\ge\max_a\mathbb E[X_a]$. Double DQN decouples *selection* from *evaluation*:

$$
y=r+\gamma(1-d)\,Q_{\bar\phi}\big(s',\arg\max_{a'}Q_\phi(s',a')\big).
$$

The bias is easy to see numerically:

```python
import torch

torch.manual_seed(0)
true_q = torch.zeros(10)                       # 10 actions, all truly worth 0
noisy_a = true_q + torch.randn(100000, 10)     # estimate 1 (selects)
noisy_b = true_q + torch.randn(100000, 10)     # independent estimate 2 (evaluates)
single = noisy_a.max(1).values.mean()
double = noisy_b.gather(1, noisy_a.argmax(1, keepdim=True)).mean()
print(f"E[max] with one estimator: {single:.3f}   double estimator: {double:.3f}   truth: 0")
```

**What you should see.** `E[max] with one estimator: 1.536   double estimator: -0.003   truth: 0`. The single-estimator value is the expected maximum of 10 standard normals (about 1.54); the double estimator is unbiased here because the evaluating estimate is independent of the selection.

Now the full DQN on Catch, with a tensor ring-buffer, $\epsilon$-greedy exploration decaying linearly from 1 to 0.05, a hard target update every 100 steps and an option for the Double DQN target:

```python
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class VecCatch:
    def __init__(s, n, rows=7, cols=5, seed=0):
        s.n, s.rows, s.cols = n, rows, cols
        s.g = torch.Generator().manual_seed(seed)
        s.ball = torch.zeros(n, 2, dtype=torch.long); s.pad = torch.zeros(n, dtype=torch.long)
        s.reset_idx(torch.ones(n, dtype=torch.bool))
    def reset_idx(s, m):
        s.ball[m, 0] = 0; s.ball[m, 1] = torch.randint(0, s.cols, (int(m.sum()),), generator=s.g)
        s.pad[m] = s.cols // 2
    def obs(s):
        b = torch.zeros(s.n, s.rows, s.cols); i = torch.arange(s.n)
        b[i, s.ball[:, 0], s.ball[:, 1]] = 1.0; b[i, s.rows - 1, s.pad] = 1.0
        return b.flatten(1)
    def reset(s):
        s.reset_idx(torch.ones(s.n, dtype=torch.bool)); return s.obs()
    def step(s, a):
        s.pad = (s.pad + a - 1).clamp(0, s.cols - 1); s.ball[:, 0] += 1
        done = s.ball[:, 0] == s.rows - 1
        r = torch.where(done, torch.where(s.pad == s.ball[:, 1], 1.0, -1.0), 0.0)
        fin = s.obs(); s.reset_idx(done)
        return s.obs(), r, done, fin


class Replay:
    def __init__(self, cap, dim):
        self.o = torch.zeros(cap, dim); self.a = torch.zeros(cap, dtype=torch.long)
        self.r = torch.zeros(cap); self.o2 = torch.zeros(cap, dim); self.d = torch.zeros(cap)
        self.cap, self.ptr, self.size = cap, 0, 0
    def add(self, o, a, r, o2, d):
        idx = (torch.arange(len(o)) + self.ptr) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx] = o, a, r, o2, d.float()
        self.ptr = (self.ptr + len(o)) % self.cap
        self.size = min(self.size + len(o), self.cap)
    def sample(self, b):
        j = torch.randint(0, self.size, (b,))
        return self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j]


def train_dqn(double, steps=1500, N=8, gamma=0.99, seed=0):
    torch.manual_seed(seed)
    env = VecCatch(N, seed=seed)
    D = env.rows * env.cols
    q = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 3))
    qt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf = Replay(10000, D)
    obs = env.reset()
    for step in range(steps):
        eps = max(0.05, 1 - step / 750)
        with torch.no_grad():
            a = q(obs).argmax(1)
        rnd = torch.rand(N) < eps
        a[rnd] = torch.randint(0, 3, (int(rnd.sum()),))
        nobs, r, done, fin = env.step(a)
        buf.add(obs, a, r, fin, done)          # successor = final obs, not the reset obs
        obs = nobs
        if buf.size >= 256:
            o, a_, r_, o2, d_ = buf.sample(128)
            with torch.no_grad():
                if double:
                    a2 = q(o2).argmax(1, keepdim=True)
                    nxt = qt(o2).gather(1, a2).squeeze(1)
                else:
                    nxt = qt(o2).max(1).values
                y = r_ + gamma * (1 - d_) * nxt
            pred = q(o).gather(1, a_[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            qt.load_state_dict(q.state_dict())
    # greedy evaluation on 1000 fresh balls
    ev = VecCatch(1000, seed=123); o = ev.reset()
    with torch.no_grad():
        for _ in range(ev.rows - 1):
            o, r, d, _ = ev.step(q(o).argmax(1))
        start_q = q(VecCatch(1000, seed=5).reset()).max(1).values.mean().item()
    return (r > 0).float().mean().item(), start_q


torch.set_num_threads(1)
t0 = time.time()
for double in (False, True):
    rate, q0 = train_dqn(double)
    print(f"double={double!s:5s} greedy catch rate {rate:.3f}   mean max_a Q(s0,a) {q0:.3f}")
print(f"wall time {time.time() - t0:.1f} s")
```

**What you should see.** Both variants reach a greedy catch rate of `1.000` (the optimum). The learned value of the start state is `1.015` for vanilla DQN — *above* the largest achievable value of 0.951, the overestimation bias of the max operator in action — and `0.981` for Double DQN, closer to the truth. The run took `23.1 s` on our small CPU. The true value of the start state under the optimal policy is $\gamma^5\cdot1=0.951$ (the reward arrives on the 6th step), so a mean $\max_aQ(s_0,a)$ close to 0.95 tells us the network has learned not only the right actions but the right *values*.

!!! warning "Pitfalls"
    - Computing the target with gradients enabled (forgetting `torch.no_grad()` or `.detach()`): the loss then also moves the target network's input path, and with a shared network ($\bar\phi=\phi$) the update is no longer Q-learning.
    - Bootstrapping through terminal transitions: the `(1 - d)` factor must be there, and $d$ must be **terminated**, not truncated (section 22.9).
    - Storing the *reset* observation as $s'$ when an episode ends: the auto-reset environment returns it, but the correct successor is `final_obs`.
    - `q(o).gather(1, a)` with `a` of shape `(B,)`: `gather` needs an index with the same number of dimensions, `(B, 1)`.
    - Exploration that never decays (or decays too fast): plot $\epsilon$ alongside the return.

## 22.6 Actor-critic methods and GAE

### 22.6.1 Learning a critic

Actor-critic methods learn a policy $\pi_\theta$ (the actor) and a value function $V_\phi$ (the critic) that serves as the baseline and as a bootstrapping device. The one-step TD error

$$
\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)
$$

is an estimate of the advantage $A(s_t,a_t)$ with low variance but bias (if $V_\phi$ is wrong). The $n$-step return $G^{(n)}_t=\sum_{k=0}^{n-1}\gamma^kr_{t+k}+\gamma^nV_\phi(s_{t+n})$ trades bias against variance through $n$.

### 22.6.2 Generalized advantage estimation

Schulman et al. (2016) proposed an exponentially weighted average of all $n$-step advantage estimates,

$$
\hat A^{\mathrm{GAE}(\gamma,\lambda)}_t=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l},\qquad\text{computed backwards as}\quad \hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}.
$$

Two limits pin down its meaning: $\lambda=0$ gives the one-step TD error $\delta_t$ (low variance, high bias), and $\lambda=1$ gives $G_t-V(s_t)$, the Monte Carlo advantage (no bias from $V$ in the return, high variance) — because the sum of TD errors telescopes. We verify both limits numerically.

```python
import torch

def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """rewards, values, dones: (T, N); last_value: (N,) = V(s_T). Returns (adv, returns)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    run = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nonterm * next_v - values[t]
        run = delta + gamma * lam * nonterm * run
        adv[t] = run
    return adv, adv + values          # returns = targets for the critic

torch.manual_seed(0)
T, N, gamma = 8, 4, 0.9
r = torch.randn(T, N); v = torch.randn(T, N); last = torch.randn(N)
d = torch.zeros(T, N); d[3, 1] = 1.0

# lambda = 0 -> one-step TD errors
a0, _ = gae(r, v, d, last, gamma, 0.0)
next_v = torch.cat([v[1:], last[None]])
td = r + gamma * (1 - d) * next_v - v
print("lambda=0 equals TD error:", torch.allclose(a0, td))

# lambda = 1 -> discounted return (bootstrapped at the end) minus V
a1, ret1 = gae(r, v, d, last, gamma, 1.0)
G = torch.zeros_like(r); run = last.clone()
for t in reversed(range(T)):
    run = r[t] + gamma * (1 - d[t]) * run
    G[t] = run
print("lambda=1 equals G - V    :", torch.allclose(a1, G - v, atol=1e-6))
print("critic targets = G       :", torch.allclose(ret1, G, atol=1e-6))
```

**What you should see.** All three checks print `True`: $\lambda=0$ reproduces the TD errors, $\lambda=1$ reproduces $G_t-V(s_t)$ including the episode boundary in environment 1, and `adv + values` are exactly the bootstrapped Monte Carlo returns that the critic should regress to.

### 22.6.3 Advantage actor-critic (A2C)

A2C (the synchronous version of A3C, Mnih et al., 2016) collects $n$ steps from $N$ parallel environments, computes $n$-step returns bootstrapped from $V_\phi$, and minimizes

$$
\mathcal L=-\frac1{nN}\sum\log\pi_\theta(a_t\mid s_t)\,\hat A_t+c_v\frac1{nN}\sum\big(V_\phi(s_t)-\hat G_t\big)^2-c_e\frac1{nN}\sum\mathcal H\big[\pi_\theta(\cdot\mid s_t)\big].
$$

The entropy bonus $\mathcal H$ discourages premature collapse to a deterministic policy. Here actor and critic share a body; the advantage is `.detach()`-ed in the policy term but *not* in the value term (the value term is the critic's regression loss). Truncated episodes are handled by adding $\gamma V(s_{\text{final}})$ to the last reward and then treating the step as done — a compact trick equivalent to bootstrapping.

```python
import math
import time
import torch
import torch.nn as nn


class VecCartPole:  # same dynamics as section 22.2, compact
    def __init__(self, n, max_steps=200, seed=0):
        self.n, self.T = n, max_steps
        self.g = torch.Generator().manual_seed(seed)
        self.s = torch.zeros(n, 4); self.t = torch.zeros(n, dtype=torch.long)
        self.reset()
    def reset(self, m=None):
        m = torch.ones(self.n, dtype=torch.bool) if m is None else m
        self.s[m] = (torch.rand(int(m.sum()), 4, generator=self.g) - 0.5) * 0.1; self.t[m] = 0
        return self.s.clone()
    def step(self, a):
        x, xd, th, thd = self.s.unbind(1); f = (a.float() * 2 - 1) * 10.0
        ct, st = th.cos(), th.sin(); tmp = (f + 0.05 * thd**2 * st) / 1.1
        tha = (9.8 * st - ct * tmp) / (0.5 * (4 / 3 - 0.1 * ct**2 / 1.1)); xa = tmp - 0.05 * tha * ct / 1.1
        self.s = torch.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1); self.t += 1
        term = (self.s[:, 0].abs() > 2.4) | (self.s[:, 2].abs() > 12 * math.pi / 180)
        trunc = (self.t >= self.T) & ~term; fin = self.s.clone(); self.reset(term | trunc)
        return self.s.clone(), torch.ones(self.n), term, trunc, fin


torch.manual_seed(0)
torch.set_num_threads(1)
N, n, gamma = 16, 16, 0.99
env = VecCartPole(N, seed=2)
body = nn.Sequential(nn.Linear(4, 64), nn.Tanh())
pi_head, v_head = nn.Linear(64, 2), nn.Linear(64, 1)
params = [*body.parameters(), *pi_head.parameters(), *v_head.parameters()]
opt = torch.optim.Adam(params, lr=2e-3)
obs = env.reset(); ep_len = torch.zeros(N); finished = []
t0 = time.time()
for upd in range(700):
    LP, V, R, D, H = [], [], [], [], []
    for t in range(n):
        h = body(obs)
        d = torch.distributions.Categorical(logits=pi_head(h))
        a = d.sample()
        nobs, r, term, trunc, fin = env.step(a)
        with torch.no_grad():                       # bootstrap time-limit truncation
            r = r + gamma * v_head(body(fin)).squeeze(-1) * trunc.float()
        LP.append(d.log_prob(a)); V.append(v_head(h).squeeze(-1)); R.append(r)
        D.append((term | trunc).float()); H.append(d.entropy())
        ep_len += 1
        for i in torch.nonzero(term | trunc).flatten().tolist():
            finished.append(ep_len[i].item()); ep_len[i] = 0
        obs = nobs
    with torch.no_grad():
        ret = v_head(body(obs)).squeeze(-1)
    rets = []
    for t in reversed(range(n)):
        ret = R[t] + gamma * ret * (1 - D[t])
        rets.append(ret)
    rets = torch.stack(rets[::-1])
    V = torch.stack(V)
    adv = rets - V
    loss = (-(torch.stack(LP) * adv.detach()).mean()
            + 0.5 * adv.pow(2).mean()
            - 0.01 * torch.stack(H).mean())
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(params, 0.5); opt.step()
    if upd % 100 == 99:
        print(f"update {upd + 1:4d}  mean length of last 20 episodes {sum(finished[-20:]) / 20:6.1f}")
print(f"wall time {time.time() - t0:.1f} s")
```

**What you should see.** The mean length of the last 20 finished episodes goes `64.3`, `109.8`, `144.4`, `144.6`, `129.3`, `122.1`, `172.2` at updates 100 to 700: clear learning, but with a dip in the middle. On our loaded CPU the run took about a minute (`53.8 s`). This noisy, non-monotone learning curve is typical of plain A2C: each batch of $16\times16=256$ transitions is used for exactly one gradient step, and a single bad step can undo progress. PPO (next section) addresses exactly this.

!!! warning "Pitfalls"
    - Not detaching the advantage in the policy term: the policy loss then also trains the critic, in the wrong direction (it would *increase* $V$ where the policy term likes it).
    - Using the same scale for value and policy losses when the rewards are large: the value loss dominates the shared body. Normalize returns or use separate networks.
    - Computing $V(s_{t+1})$ for the last step from the *reset* observation of a finished environment.
## 22.7 Proximal Policy Optimization

### 22.7.1 From one gradient step to a trust region

On-policy data are expensive: after one gradient step the data no longer come from the current policy. Can we reuse a batch for several steps? Write the objective in terms of the old policy $\pi_{\text{old}}$ that collected the data, using importance sampling:

$$
L^{\mathrm{IS}}(\theta)=\mathbb E_{(s,a)\sim\pi_{\text{old}}}\big[\rho_t(\theta)\hat A_t\big],\qquad\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}.
$$

At $\theta=\theta_{\text{old}}$, $\nabla_\theta L^{\mathrm{IS}}=\mathbb E[\hat A_t\nabla\log\pi_\theta]$ — the ordinary policy gradient. But maximizing $L^{\mathrm{IS}}$ far away from $\theta_{\text{old}}$ is unreliable: the state distribution has also changed, and the ratio can explode. TRPO (Schulman et al., 2015) constrains $\mathrm{KL}(\pi_{\text{old}}\|\pi_\theta)\le\delta$ with a second-order method. **PPO** (Schulman et al., 2017) gets most of the benefit with first-order SGD by *clipping*:

$$
L^{\mathrm{CLIP}}(\theta)=\mathbb E\Big[\min\big(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big].
$$

Read it case by case. If $\hat A_t>0$, the objective grows with $\rho_t$ only until $\rho_t=1+\epsilon$; beyond that it is flat, so the gradient is zero and there is no incentive to move further. If $\hat A_t<0$, it is flat once $\rho_t<1-\epsilon$. The `min` makes the objective a *pessimistic* bound: when the clipped term would be *more* optimistic (e.g. $\hat A>0,\ \rho<1-\epsilon$), the unclipped term is used and the gradient still pushes the probability back up.

A full PPO update therefore:

1. collects $T$ steps from $N$ environments with $\pi_{\text{old}}$, storing `log_prob` of every action;
2. computes GAE advantages and value targets;
3. runs $K$ epochs of minibatch SGD on $-L^{\mathrm{CLIP}}+c_v L^{V}-c_e\mathcal H$, normalizing advantages per minibatch and clipping the gradient norm;
4. monitors the approximate KL $\widehat{\mathrm{KL}}\approx\mathbb E[(\rho-1)-\log\rho]$ (a non-negative, low-variance estimator; Schulman, 2020) and the *clip fraction* — the share of samples whose ratio left $[1-\epsilon,1+\epsilon]$. Values of KL around 0.01–0.02 and clip fractions of 0.1–0.3 are typical of healthy runs.

### 22.7.2 PPO for discrete actions

```python
import math
import time
import torch
import torch.nn as nn


class VecCartPole:  # same dynamics as section 22.2, compact
    def __init__(self, n, max_steps=200, seed=0):
        self.n, self.T = n, max_steps
        self.g = torch.Generator().manual_seed(seed)
        self.s = torch.zeros(n, 4); self.t = torch.zeros(n, dtype=torch.long)
        self.reset()
    def reset(self, m=None):
        m = torch.ones(self.n, dtype=torch.bool) if m is None else m
        self.s[m] = (torch.rand(int(m.sum()), 4, generator=self.g) - 0.5) * 0.1; self.t[m] = 0
        return self.s.clone()
    def step(self, a):
        x, xd, th, thd = self.s.unbind(1); f = (a.float() * 2 - 1) * 10.0
        ct, st = th.cos(), th.sin(); tmp = (f + 0.05 * thd**2 * st) / 1.1
        tha = (9.8 * st - ct * tmp) / (0.5 * (4 / 3 - 0.1 * ct**2 / 1.1)); xa = tmp - 0.05 * tha * ct / 1.1
        self.s = torch.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1); self.t += 1
        term = (self.s[:, 0].abs() > 2.4) | (self.s[:, 2].abs() > 12 * math.pi / 180)
        trunc = (self.t >= self.T) & ~term; fin = self.s.clone(); self.reset(term | trunc)
        return self.s.clone(), torch.ones(self.n), term, trunc, fin


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=4, n_act=2, hidden=64):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, n_act))
        self.v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                               nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)      # near-uniform initial policy
        nn.init.zeros_(self.pi[-1].bias)
    def dist(self, o):
        return torch.distributions.Categorical(logits=self.pi(o))
    def value(self, o):
        return self.v(o).squeeze(-1)


torch.manual_seed(0)
torch.set_num_threads(1)
N, T, gamma, lam, clip, epochs, mb_size = 16, 64, 0.99, 0.95, 0.2, 4, 256
env = VecCartPole(N, seed=0)
ac = ActorCritic()
opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
obs = env.reset(); ep_len = torch.zeros(N); finished = []
t0 = time.time()
for it in range(50):
    # 1) rollout with the old policy
    O, A, LP, R, D, V = [], [], [], [], [], []
    with torch.no_grad():
        for t in range(T):
            d = ac.dist(obs); a = d.sample()
            nobs, r, term, trunc, fin = env.step(a)
            r = r + gamma * ac.value(fin) * trunc.float()      # bootstrap time limits
            O.append(obs); A.append(a); LP.append(d.log_prob(a)); R.append(r)
            D.append((term | trunc).float()); V.append(ac.value(obs))
            ep_len += 1
            for i in torch.nonzero(term | trunc).flatten().tolist():
                finished.append(ep_len[i].item()); ep_len[i] = 0
            obs = nobs
        # 2) GAE
        V, R, D = torch.stack(V), torch.stack(R), torch.stack(D)
        last_v = ac.value(obs)
        adv = torch.zeros(T, N); run = torch.zeros(N)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[t + 1]
            delta = R[t] + gamma * nv * (1 - D[t]) - V[t]
            run = delta + gamma * lam * (1 - D[t]) * run
            adv[t] = run
        ret = adv + V
    O, A, LP = torch.stack(O).flatten(0, 1), torch.stack(A).flatten(), torch.stack(LP).flatten()
    adv, ret = adv.flatten(), ret.flatten()
    # 3) K epochs of minibatch updates
    kls, clipfracs = [], []
    for epoch in range(epochs):
        for mb in torch.randperm(T * N).split(mb_size):
            d = ac.dist(O[mb]); logp = d.log_prob(A[mb])
            log_ratio = logp - LP[mb]; ratio = log_ratio.exp()
            a_ = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
            pg_loss = -torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_).mean()
            v_loss = (ac.value(O[mb]) - ret[mb]).pow(2).mean()
            loss = pg_loss + 0.5 * v_loss - 0.01 * d.entropy().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
            with torch.no_grad():                               # 4) diagnostics
                kls.append(((ratio - 1) - log_ratio).mean().item())
                clipfracs.append(((ratio - 1).abs() > clip).float().mean().item())
    if it % 10 == 9:
        recent = finished[-20:]
        print(f"iter {it + 1:3d}  episodes {len(finished):4d}  mean len {sum(recent) / len(recent):6.1f}"
              f"  approx KL {sum(kls) / len(kls):.4f}  clip frac {sum(clipfracs) / len(clipfracs):.3f}")
print(f"wall time {time.time() - t0:.1f} s")
```

**What you should see.** PPO reaches a mean episode length of `151.2` after only 10 iterations (196 episodes) and `199.5` after 20, and is at the maximum `200.0` from iteration 40 on, using fewer environment steps than REINFORCE or A2C ($50\times64\times16=51{,}200$ steps in total). The diagnostics stay in the healthy range: approximate KL around `0.003`–`0.004` and clip fractions of `0.03`–`0.06`, except for a burst at iteration 30 (`0.0307` and `0.200`) when the policy made a larger move — exactly the situation the clipping is there to contain. The run took `15.7 s` on our CPU.

The PPO "37 implementation details" paper (Huang et al., 2022) catalogues the choices above and more: orthogonal initialization with a small gain on the policy head, advantage normalization per minibatch, global gradient clipping at 0.5, learning-rate annealing, separate or shared networks, value-function clipping, observation and reward normalization. Each one matters on some benchmark; none matters on all.

!!! warning "Pitfalls"
    - Recomputing `LP` (old log-probs) inside the update loop: then $\rho\equiv1$ at every step and PPO degenerates to many vanilla PG steps on stale data. The old log-probs must be stored at collection time.
    - Too many epochs or too large a learning rate: the clip only zeroes the gradient of samples that left the trust region; the others keep pushing, so KL can still blow up. Early stopping when the approximate KL exceeds a threshold (e.g. 0.02–0.05) is a cheap safety net.
    - Normalizing advantages over a tiny minibatch (size 1–4): the standard deviation is meaningless.
    - Forgetting `torch.no_grad()` during collection: the graph of the whole rollout is kept in memory and backpropagated through on the first update.

## 22.8 Continuous control: a damped particle

For continuous actions only the policy head changes. A diagonal Gaussian with a learned state-independent log-standard-deviation is the PPO default; the log-probability of a multi-dimensional action is the *sum* over dimensions. Our environment is a physics toy that nevertheless has the structure of real control problems: a particle on a line with viscous damping, $\dot v=a-0.5v$, $\dot x=v$, integrated with $\Delta t=0.1$; the agent applies a bounded force $a\in[-1,1]$ and pays a quadratic cost $x^2+0.1v^2+0.01a^2$ for 50 steps. This is a linear-quadratic regulator (LQR) problem in disguise, so we know that a good policy is approximately linear state feedback $a\approx-k_xx-k_vv$, and we can check whether PPO discovers it.

```python
import time
import torch
import torch.nn as nn


class VecPointMass:
    """Damped particle on a line; action = force in [-1, 1]; goal: park at x = 0."""
    def __init__(self, n, T=50, seed=0):
        self.n, self.T = n, T
        self.g = torch.Generator().manual_seed(seed)
        self.reset()
    def reset(self):
        self.x = torch.rand(self.n, generator=self.g) * 4 - 2
        self.v = torch.zeros(self.n); self.t = 0
        return torch.stack([self.x, self.v], 1)
    def step(self, a):
        a = a.clamp(-1, 1); dt = 0.1                     # clip only what is executed
        self.v = self.v + dt * (a - 0.5 * self.v)
        self.x = self.x + dt * self.v
        self.t += 1
        r = -(self.x**2 + 0.1 * self.v**2 + 0.01 * a**2)
        return torch.stack([self.x, self.v], 1), r, self.t >= self.T


class GaussianAC(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((1,), -0.5))
        self.v = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 1))
    def dist(self, o):
        return torch.distributions.Normal(self.mu(o), self.log_std.exp())


torch.manual_seed(0)
torch.set_num_threads(1)
N, gamma, lam = 32, 0.99, 0.95
env = VecPointMass(N)
ac = GaussianAC()
opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
t0 = time.time()
for it in range(40):
    o = env.reset(); O, A, LP, R, V = [], [], [], [], []
    with torch.no_grad():
        for t in range(env.T):
            d = ac.dist(o); a = d.sample()
            O.append(o); A.append(a); LP.append(d.log_prob(a).sum(-1)); V.append(ac.v(o).squeeze(-1))
            o, r, done = env.step(a.squeeze(-1)); R.append(r)
        V.append(torch.zeros(N))         # fixed horizon: no value after the last step
        adv = torch.zeros(env.T, N); run = torch.zeros(N)
        for t in reversed(range(env.T)):
            run = R[t] + gamma * V[t + 1] - V[t] + gamma * lam * run
            adv[t] = run
        ret = adv + torch.stack(V[:-1])
    O, A, LP = torch.stack(O).flatten(0, 1), torch.stack(A).flatten(0, 1), torch.stack(LP).flatten()
    adv, ret = adv.flatten(), ret.flatten()
    for epoch in range(5):
        for mb in torch.randperm(len(O)).split(400):
            d = ac.dist(O[mb]); ratio = (d.log_prob(A[mb]).sum(-1) - LP[mb]).exp()
            a_ = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
            loss = (-torch.min(ratio * a_, ratio.clamp(0.8, 1.2) * a_).mean()
                    + 0.5 * (ac.v(O[mb]).squeeze(-1) - ret[mb]).pow(2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
    if it % 10 == 9:
        print(f"iter {it + 1}  mean episode return {torch.stack(R).sum(0).mean():7.2f}  "
              f"policy std {ac.log_std.exp().item():.3f}")

# deterministic evaluation (use the mean action) against doing nothing
def evaluate(policy):
    e = VecPointMass(100, seed=7); o = e.reset(); total = torch.zeros(100)
    with torch.no_grad():
        for t in range(e.T):
            o, r, _ = e.step(policy(o)); total += r
    return total.mean().item(), o[:, 0].abs().mean().item()

print("PPO mean action : return %.2f, final |x| %.3f" % evaluate(lambda o: ac.mu(o).squeeze(-1)))
print("zero force      : return %.2f, final |x| %.3f" % evaluate(lambda o: torch.zeros(len(o))))
# does the policy look like linear feedback a = -kx x - kv v near the origin?
with torch.no_grad():
    grid = torch.tensor([[0.2, 0.0], [-0.2, 0.0], [0.0, 0.2], [0.0, -0.2]])
    print("mean action at (+-0.2, 0), (0, +-0.2):", [round(v, 3) for v in ac.mu(grid).squeeze(-1).tolist()])
print(f"wall time {time.time() - t0:.1f} s")
```

**What you should see.** The mean training return (stochastic policy) improves from `-33.45` to `-14.94` in 40 iterations while the policy standard deviation grows slightly (`0.659` to `0.792`; the entropy is not regularized here). Evaluated with the mean action, the policy earns `-12.80` and parks the particle at a mean $|x|$ of `0.074`, against `-63.14` and `0.970` for applying no force. Probing the mean action near the origin gives `[-0.204, 0.432, -0.067, 0.286]` at $(x,v)=(0.2,0),(-0.2,0),(0,0.2),(0,-0.2)$: the signs are those of a restoring linear feedback ($a$ decreases with $x$ and with $v$), plus an offset of about $+0.1$ that a longer run would remove. The run took `7.1 s`.

!!! warning "Pitfalls"
    - Storing the *clipped* action and computing `log_prob` of it: if the sample was outside $[-1,1]$ the stored log-probability no longer matches the stored action. Store the raw sample.
    - A learned `log_std` with no lower bound can collapse to $-\infty$ (zero exploration) or explode; clamp it (e.g. to $[-5,2]$) in harder problems.
    - Evaluating the *stochastic* policy and reporting it as the final performance: report the deterministic mean action (and say so).

## 22.9 Making RL work in practice

### 22.9.1 Termination versus truncation

When an episode is cut by a time limit, the state is not terminal, so the correct TD target is $r+\gamma V(s')$, not $r$. Treating truncation as termination teaches the critic that the world ends every $H$ steps — a bias that does not go away with more data. The simplest example: one state, reward 1 every step, $\gamma=0.9$, episodes cut every 5 steps. The true value is $1/(1-\gamma)=10$.

```python
import torch

gamma, H = 0.9, 5
for treat_as_terminal in (True, False):
    V = torch.tensor(0.0)
    for k in range(5000):
        t = k % H
        truncated = (t == H - 1)
        if truncated and treat_as_terminal:
            target = torch.tensor(1.0)                 # WRONG: no bootstrap at the time limit
        else:
            target = 1.0 + gamma * V                    # bootstrap from the same state
        V = V + 0.05 * (target - V)
    print(f"treat truncation as terminal = {treat_as_terminal!s:5s}  ->  V = {V.item():.3f}")
print("closed-form biased fixed point: 1 / (1 - 0.8 * gamma) =", round(1 / (1 - 0.8 * gamma), 3))
```

**What you should see.** Bootstrapping correctly gives `V = 10.000`. Treating truncation as termination gives `V = 3.465` — a value that oscillates with the 5-step cycle around the biased fixed point `3.571` (we print it right after a truncation step, which pulls it down). More data do not fix it: the bias is in the target, not in the noise. The biased answer is the fixed point of $V=\frac45(1+\gamma V)+\frac15\cdot1$, i.e. the average of the two kinds of target. If the agent's observation included the remaining time, termination at the limit would be a genuine property of the state and the "terminal" treatment would be correct (Pardo et al., 2018).

### 22.9.2 Observation and reward normalization

Networks learn best with inputs of order 1. In RL the input distribution changes as the policy changes, so we normalize with *running* statistics, updated with the parallel (Chan et al.) formula for combining means and variances of batches:

$$
\mu\leftarrow\mu+\delta\frac{m}{n+m},\qquad M_2\leftarrow M_2+M_{2,\text{batch}}+\delta^2\frac{nm}{n+m},\qquad\delta=\mu_{\text{batch}}-\mu .
$$

The statistics are *state* of the agent: save them with the checkpoint (as buffers of an `nn.Module`, [Chapter 7](07-nn-module.md)) and freeze them at evaluation time.

```python
import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    """Running mean/variance normalizer; statistics are buffers, saved in state_dict."""
    def __init__(self, dim, clip=10.0, eps=1e-8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("m2", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))
        self.clip, self.eps = clip, eps
    @torch.no_grad()
    def update(self, x):
        x = x.double(); m = x.shape[0]
        bmean = x.mean(0); bm2 = ((x - bmean) ** 2).sum(0)
        n = self.count; delta = bmean - self.mean; tot = n + m
        self.mean += delta * m / tot
        self.m2 += bm2 + delta**2 * n * m / tot
        self.count = tot
    def forward(self, x):
        var = self.m2 / self.count.clamp(min=1)
        y = (x.double() - self.mean) / torch.sqrt(var + self.eps)
        return y.clamp(-self.clip, self.clip).to(x.dtype)


torch.manual_seed(0)
data = torch.randn(10000, 3) * torch.tensor([1.0, 50.0, 0.01]) + torch.tensor([5.0, -100.0, 0.0])
rn = RunningNorm(3)
for chunk in data.split(37):            # streaming, uneven batch sizes
    rn.update(chunk)
print("running mean:", rn.mean.float())
print("exact mean  :", data.mean(0))
print("running std :", (rn.m2 / rn.count).sqrt().float())
print("exact std   :", data.std(0, unbiased=False))
z = rn(data)
print("normalized mean/std:", z.mean(0), z.std(0))
print("buffers in state_dict:", list(rn.state_dict().keys()))
```

**What you should see.** The streaming mean and standard deviation match the exact full-data statistics to every printed digit (`[4.9827, -100.60, -0.00016]` and `[0.9983, 50.161, 0.010014]`) even though the three features differ by four orders of magnitude in scale, the normalized data have mean $\approx0$ and standard deviation `1.0000`, and the statistics appear in `state_dict` as `['mean', 'm2', 'count']`. Accumulating in `float64` keeps the update stable over millions of samples.

For rewards, scaling by a running standard deviation of the *discounted return* (not of the raw reward) is the common choice; never shift rewards by a mean in episodic tasks with termination, because adding a constant to every reward changes the incentive to end (or prolong) the episode.

### 22.9.3 Seeds, evaluation and statistics

RL results vary enormously between seeds — Henderson et al. (2018) showed that two sets of five seeds of the *same* algorithm can look like significantly different algorithms. Good practice:

- Seed `torch`, the environment generator and any `numpy`/`random` use separately and record all seeds ([Chapter 10](10-training-loop.md)).
- Report the mean and a confidence interval over at least 5–10 seeds; prefer the interquartile mean and stratified bootstrap intervals (Agarwal et al., 2021) for aggregate claims.
- Evaluate with a separate environment instance, separate seeds and a deterministic (or explicitly stochastic) policy, at fixed intervals of environment steps — not of updates.
- Log: episode return and length, value loss, policy entropy, approximate KL and clip fraction (PPO), $\epsilon$ and mean $Q$ (DQN), gradient norms, and steps per second.

### 22.9.4 A debugging checklist

1. **Environment unit tests.** Hand-coded policies should give known returns (section 22.2). Check observation ranges, reward signs, and `terminated`/`truncated` logic.
2. **Trivial environments.** A one-step bandit; a two-step chain where the reward depends on the first action (tests credit assignment); a state-dependent bandit (tests that observations are used). Your algorithm must solve them in seconds.
3. **Shapes.** `(T, N)` versus `(N, T)`, `(B,)` versus `(B, 1)` — a `(B,)` minus `(B, 1)` broadcast silently produces a `(B, B)` matrix ([Chapter 3](03-tensors-advanced.md)); assert shapes of advantages and returns.
4. **Gradient flow.** Targets detached, advantages detached in the policy loss, no `no_grad` around the update ([Chapter 12](12-debugging-profiling.md)).
5. **Entropy and KL.** Entropy collapsing to zero early means no exploration; KL near zero means the policy is not moving (learning rate too small or advantages all zero).
6. **Value-function quality.** Explained variance $1-\mathrm{Var}[\hat G-V]/\mathrm{Var}[\hat G]$ should rise towards 1; if it stays negative, the critic is broken.

The `(B,)` versus `(B, 1)` bug deserves a demonstration because it is silent:

```python
import torch

torch.manual_seed(0)
B = 4
values = torch.randn(B, 1)            # a value head returns (B, 1)
returns = torch.randn(B)              # returns are (B,)
wrong = (values - returns).pow(2).mean()
right = (values.squeeze(-1) - returns).pow(2).mean()
print("shape of the wrong difference:", tuple((values - returns).shape))
print(f"wrong loss {wrong.item():.4f}   right loss {right.item():.4f}")
```

**What you should see.** The difference has shape `(4, 4)` and the "loss" (`2.8257`) differs from the correct one (`3.7137`). No error is raised; the critic simply learns to predict the batch mean.

## 22.10 Beyond the core algorithms

The algorithms above are the foundation; the following families build on the same PyTorch patterns.

- **Off-policy actor-critic for continuous control.** DDPG (Lillicrap et al., 2016), TD3 (Fujimoto et al., 2018: twin critics with a clipped double-Q target, delayed policy updates, target policy smoothing) and SAC (Haarnoja et al., 2018: maximum-entropy objective, tanh-squashed Gaussian with `rsample`, automatic temperature tuning). Their actor loss is $-Q_\phi(s,\tilde a_\theta(s))$, differentiated *through the critic* with the pathwise estimator of section 22.3. They use Polyak-averaged target networks; with many parameters, use the foreach kernels:

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)
critic = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 1))
target = copy.deepcopy(critic).requires_grad_(False)
with torch.no_grad():
    for p in critic.parameters():
        p.add_(1.0)                                   # pretend an update happened
tau = 0.005

@torch.no_grad()
def polyak(target, online, tau):
    tp, op = list(target.parameters()), list(online.parameters())
    torch._foreach_mul_(tp, 1 - tau)                 # one fused kernel per op over all tensors
    torch._foreach_add_(tp, op, alpha=tau)

before = target[0].bias[0].item()
polyak(target, critic, tau)
after = target[0].bias[0].item()
print(f"target bias moved from {before:.4f} to {after:.4f} (online is {critic[0].bias[0].item():.4f})")
print("expected:", round((1 - tau) * before + tau * critic[0].bias[0].item(), 4))
```

**What you should see.** The target bias moves from `-0.4073` to `-0.4023`, exactly $(1-\tau)\cdot\text{old}+\tau\cdot\text{online}$: a target network that trails the online network with a time constant of $1/\tau=200$ updates.

- **Model-based RL** learns $P$ and $r$ with a network and plans in the learned model (Dyna, MBPO, Dreamer, MuZero). With a differentiable learned model, policy gradients can be taken *through* the model.
- **Offline RL** learns from a fixed dataset without interaction (CQL, IQL, Decision Transformer); the challenge is extrapolation error on actions not in the data.
- **RL from human feedback** fine-tunes language models ([Chapter 16](16-language-models.md)) with PPO against a learned reward model, or with direct preference optimization (DPO) which removes the RL loop; the policy-gradient machinery of this chapter is exactly what runs inside.
- **Scientific control.** RL has been used to control tokamak plasma shapes (Degrave et al., 2022), steer molecular design, schedule quantum control pulses and design experiments. The pattern is always the same: a simulator as environment (often batched on accelerators), a carefully shaped reward, and PPO or SAC.
- **Scaling.** Production RL separates actors (environment stepping) from learners (gradient steps), uses V-trace or PPO to correct for policy lag, and runs environments on the accelerator itself. Distributed training is the subject of [Chapter 24](24-distributed-training.md); performance tools are in [Chapter 23](23-performance.md).
## 22.11 Worked examples

### Worked example 22.1 — Exact policy gradients by differentiating through a linear solve

For a small MDP whose $P$ and $r$ we know, the objective $J(\theta)=\rho_0^\top V^{\pi_\theta}=\rho_0^\top(I-\gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}$ is an explicit differentiable function of the policy logits. Autograd differentiates straight through `torch.linalg.solve`, so we can (1) run *exact* policy-gradient ascent and watch it approach the optimum found by value iteration, and (2) verify the policy-gradient theorem in its state-visitation form,

$$
\nabla_{\theta_{s,a}}J=d^\pi(s)\,\pi(a\mid s)\big(Q^\pi(s,a)-V^\pi(s)\big),\qquad d^\pi=\big(I-\gamma P_\pi^\top\big)^{-1}\rho_0,
$$

which holds for the tabular softmax parameterization $\pi(a\mid s)=\mathrm{softmax}(\theta_{s,\cdot})_a$.

```python
import torch

torch.manual_seed(0)
torch.set_num_threads(1)
S, A, gamma = 6, 3, 0.9
P = torch.rand(S, A, S, dtype=torch.float64)
P /= P.sum(-1, keepdim=True)                        # random transition kernel
R = torch.randn(S, A, dtype=torch.float64)
rho0 = torch.full((S,), 1.0 / S, dtype=torch.float64)
I = torch.eye(S, dtype=torch.float64)

def J(theta):
    pi = torch.softmax(theta, -1)
    P_pi = torch.einsum("sa,sat->st", pi, P)
    r_pi = (pi * R).sum(1)
    V = torch.linalg.solve(I - gamma * P_pi, r_pi)
    return rho0 @ V, V

V = torch.zeros(S, dtype=torch.float64)
for _ in range(500):
    V = (R + gamma * torch.einsum("sat,t->sa", P, V)).max(1).values
print(f"optimal J* from value iteration: {(rho0 @ V).item():.4f}")

theta = torch.zeros(S, A, dtype=torch.float64, requires_grad=True)
opt = torch.optim.SGD([theta], lr=1.0)
for k in range(301):
    j, _ = J(theta)
    if k in (0, 10, 100, 300):
        print(f"step {k:3d}  J = {j.item():.4f}")
    opt.zero_grad(); (-j).backward(); opt.step()

# policy-gradient theorem check at theta = 0
theta0 = torch.zeros(S, A, dtype=torch.float64, requires_grad=True)
j, Vpi = J(theta0)
(g,) = torch.autograd.grad(j, theta0)
pi = torch.softmax(theta0, -1).detach(); Vpi = Vpi.detach()
Q = R + gamma * torch.einsum("sat,t->sa", P, Vpi)
d = torch.linalg.solve((I - gamma * torch.einsum("sa,sat->st", pi, P)).T, rho0)
g_theorem = d[:, None] * pi * (Q - (pi * Q).sum(1, keepdim=True))
print("max |autograd - theorem| =", f"{(g - g_theorem).abs().max().item():.2e}")
```

**What you should see.** Value iteration gives $J^*=6.5056$. Exact policy-gradient ascent from the uniform policy ($J=-1.3680$) reaches `5.9543` after 10 steps, `6.4638` after 100 and `6.4921` after 300 — close to, but still below, the optimum. The autograd gradient and the theorem's formula agree to `4.16e-16`, i.e. to machine precision.

**Discussion.** The example makes three points. First, the policy-gradient theorem is not magic: it is the chain rule applied to $(I-\gamma P_\pi)^{-1}$, which autograd reproduces to machine precision. Second, the visitation weights $d^\pi(s)$ explain why sample-based policy gradients struggle in rarely visited states: their gradient is scaled by how often the current policy goes there. Third, even exact gradient ascent approaches the optimum slowly at the end (the softmax saturates as the policy becomes deterministic); natural-gradient and trust-region methods (TRPO, PPO) were invented to fix the geometry, not the noise.

### Worked example 22.2 — Learning a quantum control pulse with REINFORCE

A two-level system (a qubit, or a spin-1/2 in a magnetic field) has Hamiltonian $H(t)=\Delta\sigma_z+u(t)\,\Omega\sigma_x$, where $\Delta$ is the detuning and $u(t)\in\{-1,0,+1\}$ is a piecewise-constant control field. Starting in $|0\rangle$, we want to end in $|1\rangle$ after $T=16$ steps of length $\Delta t=0.25$; the reward is the final **fidelity** $F=|\langle1|\psi(T)\rangle|^2$, given only at the end (a sparse reward). The three propagators $U_u=e^{-iH_u\Delta t}$ are precomputed with `torch.linalg.matrix_exp` on complex tensors ([Chapter 6](06-numerics-linalg.md)). The policy is *open-loop*: one categorical distribution per time step, parameterized by a `(T, 3)` table of logits; a batch of $N=64$ pulse sequences is simulated in parallel with `einsum`. This setting — a simulator, a discrete control alphabet and a terminal fidelity reward — is the one studied by Bukov et al. (2018) for quantum state preparation.

```python
import time
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(1)
sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
delta, omega, dt, T, N = 1.0, 2.0, 0.25, 16, 64
U = torch.stack([torch.linalg.matrix_exp(-1j * dt * (delta * sz + u * omega * sx)) for u in (-1.0, 0.0, 1.0)])

def fidelity(actions):                       # actions: (N, T) in {0, 1, 2}
    psi = torch.zeros(actions.shape[0], 2, dtype=torch.complex128)
    psi[:, 0] = 1.0
    for t in range(T):
        psi = torch.einsum("nij,nj->ni", U[actions[:, t]], psi)
    return psi[:, 1].abs() ** 2

logits = nn.Parameter(torch.zeros(T, 3))
opt = torch.optim.Adam([logits], lr=0.1)
print(f"random pulses: mean fidelity {fidelity(torch.randint(0, 3, (4096, T))).mean():.3f}")
t0 = time.time()
for it in range(300):
    d = torch.distributions.Categorical(logits=logits.expand(N, T, 3))
    a = d.sample()
    F = fidelity(a)
    adv = (F - F.mean()).float()             # batch-mean baseline
    loss = -(d.log_prob(a).sum(1) * adv).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 99:
        print(f"iteration {it + 1}: mean fidelity of sampled pulses {F.mean():.4f}")
best = logits.argmax(1)
print(f"most likely pulse {(best - 1).tolist()}")
print(f"its fidelity {fidelity(best[None]).item():.4f}   wall time {time.time() - t0:.1f} s")
```

**What you should see.** Random pulses reach a mean fidelity of `0.502`. After 100, 200 and 300 REINFORCE iterations the sampled pulses have mean fidelity `0.9724`, `0.9857` and `0.9926`, and the most likely pulse `[1, 1, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]` reaches `0.9963` — in about two seconds of compute (`2.2 s` here). Because the simulator is differentiable, the same problem can also be solved by gradient descent on a *continuous* pulse $u(t)$ through `matrix_exp` (the GRAPE idea); RL is the tool of choice when the controls are discrete, the simulator is a black box, or the experiment itself is the environment.

### Worked example 22.3 — A credit-assignment unit test

Before trusting an RL implementation on a hard problem, test it on an environment whose solution requires credit assignment over time but nothing else. In the *two-step chain*, the first action chooses a branch, the second action is irrelevant, and the reward (given only at step 2) depends on the first action: $+1$ for action 1, $0$ for action 0. A correct REINFORCE with reward-to-go learns to choose action 1 at step 1, and its step-2 policy should stay near uniform because the step-2 action never matters. A buggy implementation that uses only the *immediate* reward at each step (a common mistake) never learns, because the reward at step 1 is always 0.

```python
import torch
import torch.nn as nn

def run(use_reward_to_go, iters=200, N=64, seed=0):
    torch.manual_seed(seed)
    logits = nn.Parameter(torch.zeros(2, 2))         # tabular policy: one row of logits per time step
    opt = torch.optim.Adam([logits], lr=0.05)
    for _ in range(iters):
        d1 = torch.distributions.Categorical(logits=logits[0].expand(N, 2)); a1 = d1.sample()
        d2 = torch.distributions.Categorical(logits=logits[1].expand(N, 2)); a2 = d2.sample()
        r1, r2 = torch.zeros(N), a1.float()          # reward only at step 2, depends on a1
        G1, G2 = (r1 + r2, r2) if use_reward_to_go else (r1, r2)
        A1, A2 = G1 - G1.mean(), G2 - G2.mean()
        loss = -(d1.log_prob(a1) * A1 + d2.log_prob(a2) * A2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.softmax(logits, -1)[:, 1]

print("reward-to-go     P(a=1) at steps 1, 2:", [round(p, 3) for p in run(True).tolist()])
print("immediate reward P(a=1) at steps 1, 2:", [round(p, 3) for p in run(False).tolist()])
```

**What you should see.** With reward-to-go the step-1 policy chooses action 1 with probability `0.995`, while the irrelevant step-2 action stays near chance (`0.527`). With immediate rewards the step-1 policy stays at exactly `0.5`: its advantage $r_1-\bar r_1$ is identically zero, so it never receives a gradient. Meanwhile the step-2 policy drifts to `0.618` for no reason, because its 'advantage' is the reward caused by the *first* action — pure noise from its point of view. The second line is the signature of the bug: the decision that matters never learns, and the one that does not matter wanders.

## 22.12 Exercises with full solutions

**Exercise 22.1 ★ (returns by hand).** Rewards $r=(1,0,2,1)$, $\gamma=0.5$, and the episode ends after the last step. Compute $G_0,\dots,G_3$ by hand, then verify with a backward loop.

<details markdown="1"><summary>Solution</summary>

By hand, backwards: $G_3=1$; $G_2=2+0.5\cdot1=2.5$; $G_1=0+0.5\cdot2.5=1.25$; $G_0=1+0.5\cdot1.25=1.625$.

```python
import torch

r = torch.tensor([1.0, 0.0, 2.0, 1.0])
gamma, G, run = 0.5, torch.zeros(4), 0.0
for t in reversed(range(4)):
    run = r[t] + gamma * run
    G[t] = run
print(G)
```

Output: `tensor([1.6250, 1.2500, 2.5000, 1.0000])`. The loop starts at the last step with `run = 0` (terminal: no future), and each step adds the current reward to the discounted future — the recursion $G_t=r_t+\gamma G_{t+1}$ line by line.

</details>

**Exercise 22.2 ★ (score function of a categorical).** For logits $z=(0,\ln 3)$ compute $\pi$, $\log\pi(a{=}1)$, the entropy, and $\nabla_z\log\pi(a{=}1)$ by hand; check with autograd.

<details markdown="1"><summary>Solution</summary>

$\mathrm{softmax}(0,\ln3)=(1,3)/4=(0.25,0.75)$. $\log\pi(1)=\ln0.75=-0.2877$. Entropy $=-(0.25\ln0.25+0.75\ln0.75)=0.5623$. Gradient $=\mathbf e_1-\pi=(-0.25,0.25)$.

```python
import math
import torch

z = torch.tensor([0.0, math.log(3.0)], requires_grad=True)
d = torch.distributions.Categorical(logits=z)
lp = d.log_prob(torch.tensor(1))
lp.backward()
print(d.probs.detach(), round(lp.item(), 4), round(d.entropy().item(), 4), z.grad)
```

Output: `tensor([0.2500, 0.7500]) -0.2877 0.5623 tensor([-0.2500,  0.2500])`. `log_prob` is `log_softmax(z)[1]`; its gradient is one-hot minus probabilities, as derived in section 22.3.

</details>

**Exercise 22.3 ★ (batched $\epsilon$-greedy).** Write `eps_greedy(q, eps, generator)` for a `(B, K)` tensor of Q-values that returns `(B,)` actions without a Python loop. Check that with `eps=0.3` and $K=4$ the greedy action is chosen with frequency $0.7+0.3/4=0.775$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def eps_greedy(q, eps, generator=None):
    B, K = q.shape
    greedy = q.argmax(1)
    random = torch.randint(0, K, (B,), generator=generator)
    explore = torch.rand(B, generator=generator) < eps
    return torch.where(explore, random, greedy)

g = torch.Generator().manual_seed(0)
q = torch.tensor([[0.0, 1.0, 0.5, -1.0]]).expand(200000, 4)
a = eps_greedy(q, 0.3, g)
print("frequency of the greedy action:", round((a == 1).float().mean().item(), 4))
```

Output: `frequency of the greedy action: 0.7746` (vs 0.775 exactly). The random branch can also pick the greedy action, which is why the frequency is $1-\epsilon+\epsilon/K$ and not $1-\epsilon$. `torch.where` selects element-wise between the two candidate tensors.

</details>

**Exercise 22.4 ★ ($n$-step returns).** Write `nstep_returns(r, done, v_next, gamma, n)` where `v_next[t]` $=V(s_{t+1})$ for a single trajectory of length $T$. Check that $n=1$ gives the TD target and $n\ge T$ gives the Monte Carlo return bootstrapped at the end.

<details markdown="1"><summary>Solution</summary>

$G^{(n)}_t=\sum_{k=0}^{m-1}\gamma^kr_{t+k}+\gamma^{m}(1-d_{t+m-1})V(s_{t+m})$ with $m=\min(n,T-t)$ steps, cut early at a terminal.

```python
import torch

def nstep_returns(r, done, v_next, gamma, n):
    T = len(r)
    out = torch.zeros(T)
    for t in range(T):
        g, disc = 0.0, 1.0
        for k in range(t, min(t + n, T)):
            g += disc * r[k]
            disc *= gamma
            if done[k]:
                disc = 0.0
                break
        last = min(t + n, T) - 1
        out[t] = g + disc * v_next[last]         # disc = 0 if a terminal was hit
    return out

torch.manual_seed(0)
T, gamma = 5, 0.9
r, v_next = torch.randn(T), torch.randn(T)
done = torch.zeros(T); done[-1] = 0.0
td = r + gamma * (1 - done) * v_next
print("n=1 equals TD target:", torch.allclose(nstep_returns(r, done, v_next, gamma, 1), td))
G, run = torch.zeros(T), v_next[-1]
for t in reversed(range(T)):
    run = r[t] + gamma * run
    G[t] = run
print("n=T equals bootstrapped MC:", torch.allclose(nstep_returns(r, done, v_next, gamma, T), G))
```

Output: both lines print `True`. The inner loop accumulates discounted rewards; `disc` ends as $\gamma^m$ (or 0 after a terminal), and multiplying the bootstrap value by it handles both cases with one expression.

</details>

**Exercise 22.5 ★★ (iterative vs direct policy evaluation).** For a random MDP with 20 states, 3 actions and a uniform policy, compare iterative policy evaluation $V\leftarrow r_\pi+\gamma P_\pi V$ (until the max change is below $10^{-10}$) with `torch.linalg.solve`, for $\gamma=0.9$ and $0.99$. How does the number of sweeps scale?

<details markdown="1"><summary>Solution</summary>

The iteration contracts the error by a factor $\gamma$ per sweep, so reaching tolerance $\varepsilon$ from an initial error $e_0$ takes about $\log(\varepsilon/e_0)/\log\gamma$ sweeps, i.e. roughly $\propto1/(1-\gamma)$.

```python
import torch

torch.manual_seed(0)
S, A = 20, 3
P = torch.rand(S, A, S, dtype=torch.float64); P /= P.sum(-1, keepdim=True)
R = torch.randn(S, A, dtype=torch.float64)
pi = torch.full((S, A), 1 / A, dtype=torch.float64)
P_pi = torch.einsum("sa,sat->st", pi, P); r_pi = (pi * R).sum(1)
for gamma in (0.9, 0.99):
    V_direct = torch.linalg.solve(torch.eye(S, dtype=torch.float64) - gamma * P_pi, r_pi)
    V, k = torch.zeros(S, dtype=torch.float64), 0
    while True:
        V_new = r_pi + gamma * P_pi @ V
        k += 1
        if (V_new - V).abs().max() < 1e-10:
            break
        V = V_new
    print(f"gamma={gamma}: {k} sweeps, max |iterative - direct| = {(V_new - V_direct).abs().max():.1e}")
```

Output: `gamma=0.9: 192 sweeps` and `gamma=0.99: 1995 sweeps`, with differences from the direct solve of `8.2e-10` and `9.8e-09`. Ten times closer to 1 means about ten times as many sweeps — the same $1/(1-\gamma)$ "effective horizon" that makes long-horizon RL hard for bootstrapping methods.

</details>

**Exercise 22.6 ★★ (SARSA vs Q-learning on the cliff).** On a $4\times8$ grid, start at the bottom-left, goal at the bottom-right, and the cells in between on the bottom row are a cliff (reward $-100$ and back to start); every other move costs $-1$. With $\epsilon=0.1$, train tabular SARSA (on-policy target $r+\gamma Q(s',a')$ with the action actually taken next) and Q-learning for 500 episodes and compare (i) the average return during training and (ii) the greedy path length.

<details markdown="1"><summary>Solution</summary>

```python
import torch

H, W = 4, 8
start, goal = (H - 1, 0), (H - 1, W - 1)
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
def step(s, a):
    r_, c_ = s[0] + moves[a][0], s[1] + moves[a][1]
    r_, c_ = min(max(r_, 0), H - 1), min(max(c_, 0), W - 1)
    if r_ == H - 1 and 0 < c_ < W - 1:
        return start, -100.0, False                 # fell off the cliff
    return (r_, c_), -1.0, (r_, c_) == goal

def train(sarsa, episodes=500, alpha=0.5, eps=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q = torch.zeros(H, W, 4)
    def act(s):
        if torch.rand(1, generator=g).item() < eps:
            return int(torch.randint(0, 4, (1,), generator=g))
        return int(Q[s].argmax())
    returns = []
    for _ in range(episodes):
        s, a, done, total = start, None, False, 0.0
        a = act(s)
        while not done:
            s2, r, done = step(s, a)
            a2 = act(s2)
            nxt = 0.0 if done else (Q[s2][a2] if sarsa else Q[s2].max()).item()
            Q[s][a] += alpha * (r + nxt - Q[s][a])
            s, a, total = s2, a2, total + r
        returns.append(total)
    s, path = start, 0                              # greedy path length
    while s != goal and path < 50:
        s, _, _ = step(s, int(Q[s].argmax())); path += 1
    return sum(returns[-100:]) / 100, path

for name, sarsa in (("SARSA", True), ("Q-learning", False)):
    avg, path = train(sarsa)
    print(f"{name:10s} average training return (last 100) {avg:7.1f}   greedy path length {path}")
```

Output: `SARSA ... -26.9   greedy path length 13` and `Q-learning ... -34.1   greedy path length 9` (training averages depend on the seed). Q-learning learns the optimal path right along the cliff edge (up, 7 moves right, down: 9 moves) but, because it keeps exploring with $\epsilon=0.1$, it falls off often *during training*, so its online return is worse. SARSA evaluates the policy it actually follows (including exploration) and learns a safer, longer path — here along the top row, 13 moves. This is the on-policy/off-policy distinction in one picture (Sutton and Barto, Example 6.6).

</details>

**Exercise 22.7 ★★ (stable squashed-Gaussian log-prob).** Show that the naive correction $\log(1-\tanh^2u)$ fails for $|u|\gtrsim10$ in `float32`, and that $2(\log2-u-\mathrm{softplus}(-2u))$ does not.

<details markdown="1"><summary>Solution</summary>

$1-\tanh^2u=\mathrm{sech}^2u=4/(e^u+e^{-u})^2=4e^{-2u}/(1+e^{-2u})^2$, so $\log(1-\tanh^2u)=2\log2-2u-2\log(1+e^{-2u})=2(\log2-u-\mathrm{softplus}(-2u))$. The right-hand side never forms $1-\tanh^2u$, which rounds to 0 in `float32` once $\tanh u$ rounds to 1.

```python
import math
import torch
import torch.nn.functional as F

u = torch.tensor([0.5, 5.0, 10.0, 20.0])
naive = torch.log(1 - torch.tanh(u) ** 2)
stable = 2 * (math.log(2) - u - F.softplus(-2 * u))
print("naive :", naive)
print("stable:", stable)
```

Output: the naive version gives `-inf` at $u=10$ and $u=20$; the stable version gives finite values close to $2\log2-2u$ (`-18.6137` and `-38.6137`). A single `-inf` in a log-probability turns the whole PPO/SAC loss into `nan`.

</details>

**Exercise 22.8 ★★ (where the PPO clip has zero gradient).** For one sample with advantage $\hat A=+1$ and $\epsilon=0.2$, compute $\partial L^{\mathrm{CLIP}}/\partial\log\pi$ at ratios $0.5,1.0,1.3$; repeat for $\hat A=-1$. Explain each zero.

<details markdown="1"><summary>Solution</summary>

$L=\min(\rho A,\mathrm{clip}(\rho)A)$ and $\partial\rho/\partial\log\pi=\rho$. With $A>0$: for $\rho\le1+\epsilon$ the unclipped term is the min, gradient $\rho A$; for $\rho>1+\epsilon$ the clipped constant is the min, gradient 0. With $A<0$: gradient $\rho A$ for $\rho\ge1-\epsilon$, and 0 for $\rho<1-\epsilon$.

```python
import torch

for A in (1.0, -1.0):
    grads = []
    for rho in (0.5, 1.0, 1.3):
        logp = torch.tensor(float(torch.log(torch.tensor(rho))), requires_grad=True)
        ratio = logp.exp()                      # old log-prob = 0, so ratio = exp(logp)
        L = torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A)
        L.backward()
        grads.append(round(logp.grad.item(), 3))
    print(f"A={A:+.0f}: dL/dlogpi at rho=0.5, 1.0, 1.3 ->", grads)
```

Output: `A=+1: [0.5, 1.0, 0.0]` and `A=-1: [0.0, -1.0, -1.3]`. For a good action ($A>0$) the push stops once the probability has grown by 20%; for a bad action the push stops once it has *shrunk* by 20%. Note the asymmetric cases: at $\rho=0.5$ with $A>0$ the gradient is not zero (the policy made a good action less likely; PPO lets you undo that), and at $\rho=1.3$ with $A<0$ it is not zero either.

</details>

**Exercise 22.9 ★★ (DQN and Double DQN targets by hand).** A batch of two transitions has $r=(1,0)$, $d=(0,1)$, $\gamma=0.9$, online $Q_\phi(s')=[[1,3],[2,0]]$ and target $Q_{\bar\phi}(s')=[[2,1],[5,4]]$. Compute both targets by hand and with code.

<details markdown="1"><summary>Solution</summary>

DQN: $y_1=1+0.9\max(2,1)=2.8$; $y_2=0$ (terminal, $d=1$). Double DQN: online argmax for sample 1 is action 1, so $y_1=1+0.9\cdot Q_{\bar\phi}(s',1)=1+0.9\cdot1=1.9$; $y_2=0$.

```python
import torch

r, d, gamma = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), 0.9
q_online = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
q_target = torch.tensor([[2.0, 1.0], [5.0, 4.0]])
y_dqn = r + gamma * (1 - d) * q_target.max(1).values
a_star = q_online.argmax(1, keepdim=True)
y_ddqn = r + gamma * (1 - d) * q_target.gather(1, a_star).squeeze(1)
print(y_dqn, y_ddqn)
```

Output: `tensor([2.8000, 0.0000]) tensor([1.9000, 0.0000])`. The second sample's large target values (5 and 4) are ignored because the transition is terminal; Double DQN's target is lower because the action the online network likes is not the one the target network rates highest.

</details>

**Exercise 22.10 ★★ (explained variance).** Write `explained_variance(v_pred, returns)` $=1-\mathrm{Var}[G-V]/\mathrm{Var}[G]$ and evaluate it for a perfect critic, a constant critic, and a critic that predicts $-G$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

def explained_variance(v, g):
    var_g = g.var()
    return float("nan") if var_g == 0 else (1 - (g - v).var() / var_g).item()

torch.manual_seed(0)
g = torch.randn(1000) * 3 + 1
print("perfect :", round(explained_variance(g, g), 3))
print("constant:", round(explained_variance(torch.full_like(g, g.mean().item()), g), 3))
print("negated :", round(explained_variance(-g, g), 3))
```

Output: `perfect : 1.0`, `constant: 0.0`, `negated : -3.0`. A value of 1 means the critic explains all return variance; 0 means it is no better than a constant; negative values ($\mathrm{Var}[2G]=4\mathrm{Var}[G]$ gives $1-4=-3$) mean it is *worse* than predicting the mean — a clear bug signal in PPO logs.

</details>

**Exercise 22.11 ★★ (a state-dependent baseline is still unbiased).** For a contextual bandit with two states (probability 1/2 each), rewards $r(s,a)$ given by `[[1, 3], [10, 12]]`, and a softmax policy, show numerically that a baseline $b(s)$ equal to the mean reward of the state leaves the mean gradient unchanged but reduces the variance far more than a global constant baseline.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
R = torch.tensor([[1.0, 3.0], [10.0, 12.0]])
theta = torch.zeros(2, 2)                          # uniform policy in both states
N = 200000
s = torch.randint(0, 2, (N,))
a = torch.randint(0, 2, (N,))                      # uniform policy -> uniform actions
score = F.one_hot(a, 2).float() - 0.5              # grad of log pi wrt theta[s]
for name, b in [("none", torch.zeros(N)), ("global mean", torch.full((N,), R.mean().item())),
                ("state mean", R.mean(1)[s])]:
    g = torch.zeros(N, 2, 2)
    g[torch.arange(N), s] = (R[s, a] - b)[:, None] * score
    gf = g.flatten(1)
    print(f"{name:11s} mean grad {[round(x, 2) for x in gf.mean(0).tolist()]}  variance {gf.var(0).sum():.2f}")
```

Output: all three means print as the exact gradient `[-0.25, 0.25, -0.25, 0.25]` (to two decimals, with 200,000 samples), while the total variance drops from `31.55` (no baseline) to `10.37` (global mean) to `0.25` (state mean). The global baseline cannot remove the large difference between the two states' reward levels; the state-dependent one can, which is why a learned $V(s)$ is the standard baseline.

</details>

**Exercise 22.12 ★★ (truncation-aware GAE).** The chapter adds $\gamma V(s_{\text{final}})$ to the reward of a truncated step and then treats it as done. Write the "explicit" version, which keeps separate `terminated` and `truncated` arrays and a tensor of `final_values`, and prove numerically that both give identical advantages.

<details markdown="1"><summary>Solution</summary>

At a truncated step the TD error is $\delta_t=r_t+\gamma V(s_{\text{final}})-V(s_t)$, and the GAE recursion must not continue into the next episode. Adding $\gamma V(s_{\text{final}})$ to $r_t$ and setting done $=1$ produces exactly the same $\delta_t$ and the same cut.

```python
import torch

def gae_trick(r, v, done_any, last_v, gamma, lam):
    T = len(r); adv = torch.zeros_like(r); run = torch.zeros_like(last_v)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else v[t + 1]
        delta = r[t] + gamma * nv * (1 - done_any[t]) - v[t]
        run = delta + gamma * lam * (1 - done_any[t]) * run
        adv[t] = run
    return adv

def gae_explicit(r, v, term, trunc, final_v, last_v, gamma, lam):
    T = len(r); adv = torch.zeros_like(r); run = torch.zeros_like(last_v)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else v[t + 1]
        nv = torch.where(trunc[t].bool(), final_v[t], nv)       # bootstrap from the true successor
        delta = r[t] + gamma * nv * (1 - term[t]) - v[t]
        cont = 1 - torch.maximum(term[t], trunc[t])               # never continue into the next episode
        run = delta + gamma * lam * cont * run
        adv[t] = run
    return adv

torch.manual_seed(0)
T, N, gamma, lam = 10, 3, 0.99, 0.95
r, v, last_v, final_v = torch.randn(T, N), torch.randn(T, N), torch.randn(N), torch.randn(T, N)
term = torch.zeros(T, N); trunc = torch.zeros(T, N)
term[4, 0] = 1; trunc[6, 1] = 1; trunc[2, 2] = 1; term[8, 2] = 1
a1 = gae_explicit(r, v, term, trunc, final_v, last_v, gamma, lam)
a2 = gae_trick(r + gamma * final_v * trunc, v, torch.maximum(term, trunc), last_v, gamma, lam)
print("identical advantages:", torch.allclose(a1, a2, atol=1e-6))
```

Output: `identical advantages: True`. The explicit form is clearer when you also want to log truncations separately; the trick needs no extra storage.

</details>

**Exercise 22.13 ★★★ (proportional prioritized replay).** Prioritized experience replay (Schaul et al., 2016) samples transition $i$ with probability $p_i^\alpha/\sum_jp_j^\alpha$ and corrects the bias with importance weights $w_i=(N\cdot P(i))^{-\beta}/\max_jw_j$. Implement sampling with `torch.multinomial`, check the empirical frequencies, and show that the weighted mean of a per-sample quantity is unbiased for $\beta=1$.

<details markdown="1"><summary>Solution</summary>

```python
import torch

torch.manual_seed(0)
Nbuf, alpha = 5, 0.6
priority = torch.tensor([0.1, 1.0, 2.0, 4.0, 8.0])
probs = priority**alpha / (priority**alpha).sum()
idx = torch.multinomial(probs, 200000, replacement=True)
freq = torch.bincount(idx, minlength=Nbuf).float() / len(idx)
print("target probs :", [round(p, 4) for p in probs.tolist()])
print("sampled freq :", [round(p, 4) for p in freq.tolist()])

values = torch.tensor([1.0, -2.0, 3.0, 0.5, 10.0])   # e.g. per-sample losses
beta = 1.0
w = (Nbuf * probs[idx]) ** (-beta)                    # unnormalized weights
print("uniform mean           :", values.mean().item())
print("prioritized, no weights:", round(values[idx].mean().item(), 3))
print("prioritized, weighted  :", round((w * values[idx]).mean().item(), 3))
```

Output: sampled frequencies match the target probabilities to about 3 decimals; the unweighted mean of the prioritized samples is strongly biased towards the high-priority items (`4.534` versus the true `2.5`), while the importance-weighted mean recovers it up to Monte Carlo error (`2.498`). In practice the weights are divided by their maximum for stability (a constant rescaling of the step size) and $\beta$ is annealed to 1 over training; a sum-tree makes sampling $O(\log N)$ for buffers of millions.

</details>

**Exercise 22.14 ★★★ (value-function clipping).** Some PPO implementations clip the value prediction: $L^V=\max\big((V_\phi-\hat G)^2,(V_{\text{old}}+\mathrm{clip}(V_\phi-V_{\text{old}},-\epsilon,\epsilon)-\hat G)^2\big)$. For $V_{\text{old}}=0$, $\hat G=1$, $\epsilon=0.2$, plot (print) the loss and its gradient as $V_\phi$ goes from $-0.5$ to $1.5$. Where is the gradient zero, and why do Andrychowicz et al. (2021) find that this trick often hurts?

<details markdown="1"><summary>Solution</summary>

```python
import torch

v_old, G, eps = 0.0, 1.0, 0.2
for v0 in (-0.5, 0.0, 0.1, 0.3, 0.8, 1.5):
    v = torch.tensor(v0, requires_grad=True)
    unclipped = (v - G) ** 2
    clipped = (v_old + (v - v_old).clamp(-eps, eps) - G) ** 2
    loss = torch.maximum(unclipped, clipped)
    loss.backward()
    print(f"V={v0:+.1f}  loss {loss.item():.3f}  grad {v.grad.item():+.3f}")
```

Output: at $V=-0.5$ the gradient is $-3.0$ (the unclipped loss 2.25 is the max); at $V=0.0$ and $0.1$ it is $-2.0$ and $-1.8$; at $V=0.3$, $0.8$ and $1.5$ it is **0** — the prediction has moved more than $\epsilon$ from $V_{\text{old}}$, so the clipped loss $(0.2-1)^2=0.64$ is the larger one and it is constant in $V$. Even at $V=1.5$, which overshoots the target, the gradient is zero: the unclipped loss $0.25$ is smaller than $0.64$, so the max picks the flat clipped branch. So the clip freezes the critic once it has moved $\epsilon$ in one update, *even when the target is far away*. With unnormalized returns of size 100, a clip of 0.2 makes the critic crawl — the reason the trick often hurts unless returns are normalized.

</details>

**Exercise 22.15 ★★★ (REINFORCE with a learned baseline on Catch).** Train REINFORCE on `VecCatch` (copy the class from section 22.2) with a learned state-value baseline $V_\phi$ (a second small network trained by regression on the returns). Report the greedy catch rate after training.

<details markdown="1"><summary>Solution</summary>

```python
import torch
import torch.nn as nn


class VecCatch:
    def __init__(s, n, rows=7, cols=5, seed=0):
        s.n, s.rows, s.cols = n, rows, cols
        s.g = torch.Generator().manual_seed(seed)
        s.ball = torch.zeros(n, 2, dtype=torch.long); s.pad = torch.zeros(n, dtype=torch.long)
        s.reset_idx(torch.ones(n, dtype=torch.bool))
    def reset_idx(s, m):
        s.ball[m, 0] = 0; s.ball[m, 1] = torch.randint(0, s.cols, (int(m.sum()),), generator=s.g)
        s.pad[m] = s.cols // 2
    def obs(s):
        b = torch.zeros(s.n, s.rows, s.cols); i = torch.arange(s.n)
        b[i, s.ball[:, 0], s.ball[:, 1]] = 1.0; b[i, s.rows - 1, s.pad] = 1.0
        return b.flatten(1)
    def reset(s):
        s.reset_idx(torch.ones(s.n, dtype=torch.bool)); return s.obs()
    def step(s, a):
        s.pad = (s.pad + a - 1).clamp(0, s.cols - 1); s.ball[:, 0] += 1
        done = s.ball[:, 0] == s.rows - 1
        r = torch.where(done, torch.where(s.pad == s.ball[:, 1], 1.0, -1.0), 0.0)
        fin = s.obs(); s.reset_idx(done)
        return s.obs(), r, done, fin


torch.manual_seed(0)
torch.set_num_threads(1)
N, H = 64, 6                                       # every episode lasts exactly 6 steps
env = VecCatch(N, seed=0)
pi = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 3))
vf = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=3e-3)
for it in range(150):
    o = env.reset(); O, LP, R = [], [], []
    for t in range(H):
        d = torch.distributions.Categorical(logits=pi(o)); a = d.sample()
        O.append(o); LP.append(d.log_prob(a))
        o, r, done, _ = env.step(a); R.append(r)
    R = torch.stack(R)
    G = R.flip(0).cumsum(0).flip(0)                # gamma = 1: reward-to-go = reverse cumsum
    O = torch.stack(O)
    V = vf(O).squeeze(-1)
    adv = (G - V).detach()
    loss = -(torch.stack(LP) * adv).mean() + 0.5 * (V - G).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 50 == 49:
        print(f"iteration {it + 1}: training catch rate {(R[-1] > 0).float().mean():.2f}")
ev = VecCatch(1000, seed=123); o = ev.reset()
with torch.no_grad():
    for _ in range(H):
        o, r, _, _ = ev.step(pi(o).argmax(1))
print("greedy catch rate:", (r > 0).float().mean().item())
```

Output: the training catch rate (stochastic policy) is `0.41` at iteration 50, `0.80` at 100 and `0.98` at 150 and the greedy policy catches every ball (`greedy catch rate: 1.0`). Line by line: with $\gamma=1$ and fixed-length episodes, reward-to-go is a reversed cumulative sum (`flip`, `cumsum`, `flip`); the baseline is the critic's prediction, detached in the policy term; the critic is trained with its own regression term in the same loss.

</details>

## 22.13 Projects

!!! example "Project 22.1 — Soft Actor-Critic from scratch"
    Implement SAC (Haarnoja et al., 2018) for the point-mass environment of section 22.8 and for a pendulum swing-up you write yourself ($\ddot\theta=-\frac{g}{l}\sin\theta+u$, torque-limited, reward $-\theta^2-0.1\dot\theta^2-0.001u^2$). Ingredients: twin Q-networks with clipped double-Q targets, a tanh-squashed Gaussian actor trained with `rsample`, Polyak-averaged targets, and automatic entropy-temperature tuning towards a target entropy $-\dim\mathcal A$. Compare sample efficiency with PPO over 5 seeds, with confidence intervals.

!!! example "Project 22.2 — RL for quantum state preparation (science)"
    Extend Worked example 22.2 to (a) closed-loop control where the observation is the full state $|\psi_t\rangle$ (real and imaginary parts), (b) a chain of 4 interacting spins (Ising Hamiltonian with transverse-field control, $2^4$-dimensional state, `matrix_exp` of $16\times16$ matrices), and (c) noise in $\Delta$ during training (robust control). Compare with gradient-based pulse optimization through `matrix_exp` (GRAPE) on the same budget of simulator calls. When does RL win?

!!! example "Project 22.3 — Learning an annealing schedule (science)"
    Simulated annealing of a 2D Ising model ($16\times16$, vectorized checkerboard Metropolis in PyTorch) with a fixed number of sweeps. The agent observes (energy, magnetization, acceptance rate, remaining sweeps) and chooses the next temperature from a discrete set; the reward is minus the final energy. Compare the learned schedule with linear and exponential schedules, and with the true ground-state energy. Does the agent discover that cooling must slow down near the critical temperature $T_c\approx2.269$?

!!! example "Project 22.4 — A minimal PPO library with tests"
    Package the PPO of section 22.7 as a small library: an environment protocol, a rollout buffer with `(T, N)` tensors, GAE with truncation handling, the update with KL early stopping and learning-rate annealing, running observation normalization, and evaluation. Write unit tests for every function using the exact checks of this chapter (GAE limits, returns by hand, the two-step chain), and run them in CI ([Chapter 31](31-research-engineering.md)).

## 22.14 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Sample efficiency: deep RL still needs millions of interactions where humans need a few | Model-based RL with learned world models (Dreamer, MuZero), data augmentation, self-predictive representations, high update-to-data ratios with resets | NeurIPS, ICML, ICLR |
| Reliable evaluation and reproducibility | Statistical protocols (interquartile mean, bootstrap CIs), standardized benchmarks, reporting over many seeds, open implementations with all details | NeurIPS Datasets & Benchmarks, TMLR, JMLR |
| Offline RL and safe deployment from logged data | Conservative value estimation (CQL, IQL), uncertainty-aware policies, off-policy evaluation with confidence bounds | ICML, NeurIPS, L4DC |
| RL for scientific discovery and control (plasma, quantum control, materials synthesis, experiment design) | Fast differentiable or GPU-batched simulators, sim-to-real transfer, reward design from physical objectives, hybrid RL plus gradient-based optimal control | Nature, Physical Review X, PRL, Nature Machine Intelligence |
| Alignment of large models via RL (RLHF, reward hacking) | Preference optimization without RL (DPO and variants), process rewards, KL-regularized objectives, robust reward models | ICLR, NeurIPS, ACL |

## 22.15 Summary

- An MDP is $(\mathcal S,\mathcal A,P,r,\gamma)$; returns obey $G_t=r_t+\gamma G_{t+1}$; with known dynamics, policy evaluation is a linear solve and value iteration is a contraction.
- Write environments as batched tensor code with a `reset`/`step` API, auto-reset, an own `Generator`, and **separate `terminated` and `truncated` flags**; bootstrap at truncation.
- `torch.distributions` turns network outputs into policies: use `logits=`, sum Gaussian log-probs over action dimensions, mask illegal actions with `finfo.min`, squash with the stable tanh correction, and know `sample` (score function) from `rsample` (pathwise).
- REINFORCE: surrogate loss $-\log\pi\cdot\hat A$ with detached advantages; reward-to-go and baselines reduce variance without bias.
- Q-learning bootstraps from $\max_{a'}Q$; DQN adds replay, a target network and the Huber loss; Double DQN reduces the max-operator overestimation.
- Actor-critic methods learn $V_\phi$ as baseline and bootstrap target; GAE($\lambda$) interpolates between TD ($\lambda=0$) and Monte Carlo ($\lambda=1$).
- PPO reuses each batch for several epochs with a clipped importance ratio; store old log-probs, normalize advantages, clip gradients, monitor approximate KL and clip fraction.
- Debug with known-answer environments, shape assertions, explained variance, entropy and KL curves, and many seeds.

**Quiz:** [100 questions on this chapter](../quizzes/22-reinforcement-learning-quiz.md)

**Further reading:**

- PyTorch documentation: `torch.distributions` (Probability distributions) at [pytorch.org/docs/stable/distributions.html](https://pytorch.org/docs/stable/distributions.html).
- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018).
- R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning" (1992).
- V. Mnih et al., "Human-level control through deep reinforcement learning" (2015); H. van Hasselt, A. Guez, D. Silver, "Deep reinforcement learning with double Q-learning" (2016).
- J. Schulman et al., "High-dimensional continuous control using generalized advantage estimation" (2016); J. Schulman et al., "Proximal policy optimization algorithms" (2017).
- T. Haarnoja et al., "Soft actor-critic" (2018); S. Fujimoto, H. van Hoof, D. Meger, "Addressing function approximation error in actor-critic methods" (2018).
- S. Huang et al., "The 37 implementation details of proximal policy optimization" (2022); M. Andrychowicz et al., "What matters in on-policy reinforcement learning?" (2021).
- P. Henderson et al., "Deep reinforcement learning that matters" (2018); R. Agarwal et al., "Deep reinforcement learning at the edge of the statistical precipice" (2021).
- M. Bukov et al., "Reinforcement learning in different phases of quantum control" (2018); J. Degrave et al., "Magnetic control of tokamak plasmas through deep reinforcement learning" (2022).
