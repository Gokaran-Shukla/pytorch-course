# Chapter 22 quiz — Reinforcement learning in PyTorch

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

This quiz has 100 questions organized by the concepts of [Chapter 22](../chapters/22-reinforcement-learning.md). Questions marked *single* have exactly one correct option; questions marked *multiple — select all that apply* have one or more. Answer first, then open the explanation: every option is discussed, including why the wrong ones are wrong. Code outputs quoted in the answers were obtained by running the code with PyTorch 2.x on a CPU.

## Part A — MDPs, Bellman equations and exact solutions (Q1–Q12)

**Q1 (single).** Rewards $r_0=r_1=r_2=1$, then the episode terminates; $\gamma=0.5$. What is $G_0$?

- (A) 3
- (B) 1.75
- (C) 1.5
- (D) 2

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $G_2=1$, $G_1=1+0.5\cdot1=1.5$, $G_0=1+0.5\cdot1.5=1.75$.

- (A) is the undiscounted sum ($\gamma=1$).
- (C) is $G_1$, one step too late.
- (D) would need $G_1=2$, i.e. $\gamma=1$ from step 1 on.

</details>

**Q2 (single).** A task gives reward $+1$ at every step forever, with $\gamma=0.99$. What is the value of every state?

- (A) 99
- (B) 100
- (C) $\infty$
- (D) 0.99

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\sum_{k\ge0}\gamma^k=1/(1-\gamma)=1/0.01=100$.

- (A) is $\gamma/(1-\gamma)$, which omits the first reward.
- (C) would hold only for $\gamma=1$.
- (D) is just $\gamma$.

</details>

**Q3 (multiple — select all that apply).** Which statements about the Bellman *expectation* equation $V^\pi=r_\pi+\gamma P_\pi V^\pi$ are true?

- (A) For $\gamma<1$ it has a unique solution $V^\pi=(I-\gamma P_\pi)^{-1}r_\pi$.
- (B) It is nonlinear in $V^\pi$ because of the policy.
- (C) It can be solved with `torch.linalg.solve(I - gamma * P_pi, r_pi)`.
- (D) Iterating $V\leftarrow r_\pi+\gamma P_\pi V$ converges for any starting $V$ when $\gamma<1$.
- (E) It requires knowing the optimal policy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) True: $P_\pi$ is stochastic, so $\gamma P_\pi$ has spectral radius $\gamma<1$ and $I-\gamma P_\pi$ is invertible.
- (B) False: for a *fixed* policy the equation is linear in $V$; the $\max$ in the *optimality* equation is what makes that one nonlinear.
- (C) True: that is exactly how section 22.1 evaluates the random policy.
- (D) True: the iteration is a $\gamma$-contraction in the max norm.
- (E) False: it evaluates *any* given policy $\pi$.

</details>

**Q4 (single).** In the Sutton–Barto 4×4 gridworld with the uniform random policy (terminal corners, reward $-1$ per step, $\gamma=1$), what is $V(1)$, the state right next to the top-left terminal corner?

- (A) $-1$
- (B) $-6$
- (C) $-14$
- (D) $-22$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The linear solve in section 22.1 gives $V(1)=-14$: a random walk next to the exit still wanders for 14 steps on average.

- (A) is the *optimal* value of that state (one step to the corner).
- (B) is not an entry of the table.
- (D) is $V(3)$, the far corner of the top row.

</details>

**Q5 (single).** Why does section 22.1 solve the policy-evaluation system only on non-terminal states when $\gamma=1$?

- (A) Because terminal states have no actions.
- (B) Because on the full state space $I-P_\pi$ is singular (absorbing states give rows with $1-1=0$ on the diagonal); restricted to transient states it is invertible.
- (C) Because `torch.linalg.solve` does not accept `float64`.
- (D) Because terminal states would make the values positive.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** An absorbing terminal state $s$ has $P_\pi[s,s]=1$, so row $s$ of $I-P_\pi$ is zero and the matrix is singular; removing the terminal states (whose value is known to be 0) leaves an invertible system as long as every policy eventually terminates.

- (A) In our code terminal states do have actions (they all loop with reward 0); that is not the reason.
- (C) `solve` works with `float64`; we use it.
- (D) Values have nothing to do with the sign issue.

</details>

**Q6 (multiple — select all that apply).** Which are true of value iteration $V\leftarrow\max_a\big(R+\gamma PV\big)$?

- (A) It is a $\gamma$-contraction in the max norm for $\gamma<1$.
- (B) Its fixed point is $V^*$.
- (C) The greedy policy w.r.t. the final $Q=R+\gamma PV$ is optimal once $V=V^*$.
- (D) It needs samples from the environment rather than $P$ and $R$.
- (E) On the gridworld of section 22.1 it converged after 3 sweeps.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A) True: $\max$ is non-expansive, and $\gamma P$ shrinks differences by $\gamma$.
- (B) True: the Bellman optimality equation is its fixed-point equation.
- (C) True: acting greedily w.r.t. $Q^*$ is optimal.
- (D) False: value iteration is a *planning* algorithm that uses the model $P,R$; Q-learning is its sample-based counterpart.
- (E) True: the longest shortest path in that grid is 3, and the code prints "converged after 3 sweeps".

</details>

**Q7 (single).** The advantage $A^\pi(s,a)$ is defined as

- (A) $Q^\pi(s,a)-V^\pi(s)$
- (B) $V^\pi(s)-Q^\pi(s,a)$
- (C) $Q^*(s,a)-Q^\pi(s,a)$
- (D) $r(s,a)-V^\pi(s)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** How much better action $a$ is than the policy's average action in $s$; $\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0$.

- (B) has the wrong sign.
- (C) is a "regret"-like quantity relative to the optimal policy, not the advantage.
- (D) ignores the future value after the action.

</details>

**Q8 (multiple — select all that apply).** Which pairs (algorithm, property) are correct?

- (A) REINFORCE — on-policy, Monte Carlo targets.
- (B) DQN — off-policy, bootstrapped targets.
- (C) PPO — off-policy, learns only a Q-function.
- (D) A2C — on-policy, learns both policy and value.
- (E) Tabular Q-learning — off-policy.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) True: data from the current policy, full returns.
- (B) True: replay buffer of old data, target $r+\gamma\max Q$.
- (C) False: PPO is on-policy (it reuses a batch only for a few epochs, corrected by the ratio) and learns a policy plus $V$.
- (D) True.
- (E) True: the $\max_{a'}$ target evaluates the greedy policy regardless of behaviour.

</details>

**Q9 (single).** What is the "deadly triad"?

- (A) Large learning rate, small batch, no normalization.
- (B) Function approximation, bootstrapping and off-policy training together, which can make TD learning diverge.
- (C) Exploration, exploitation and discounting.
- (D) Replay buffer, target network and Huber loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Sutton and Barto's term; any two of the three are usually safe, all three can diverge.

- (A) are generic optimization risks, not the triad.
- (C) are concepts, not a divergence mechanism.
- (D) are DQN's *remedies* for the triad.

</details>

**Q10 (single).** You run iterative policy evaluation to tolerance $10^{-10}$. Going from $\gamma=0.9$ to $\gamma=0.99$ multiplies the number of sweeps by roughly

- (A) 1.1
- (B) 2
- (C) 10
- (D) 100

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The error shrinks by $\gamma$ per sweep, so sweeps $\approx\log\varepsilon/\log\gamma\propto1/(1-\gamma)$; Exercise 22.5 measured 192 and 1995 sweeps.

- (A) would be the ratio of $\gamma$ values, which is not what controls convergence.
- (B) underestimates the effect of the effective horizon.
- (D) would correspond to $1/(1-\gamma)^2$.

</details>

**Q11 (multiple — select all that apply).** You plan exactly with a known model and $\gamma=0.999$. Which choices are sensible?

- (A) Use `float64` for $P$, $R$ and the solve.
- (B) Use `torch.inverse(I - gamma * P_pi) @ r_pi` because it is more accurate than `solve`.
- (C) Use `torch.linalg.solve`.
- (D) Make terminal states absorbing with zero reward.
- (E) Use `float16` to save memory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) True: $I-\gamma P_\pi$ is nearly singular for $\gamma\to1$ and loses digits in single precision.
- (B) False: forming the inverse is slower and *less* accurate than solving.
- (C) True.
- (D) True: otherwise terminal values are wrong and contaminate neighbours.
- (E) False: half precision has only about 3 decimal digits.

</details>

**Q12 (multiple — select all that apply).** In section 22.1 the greedy action printed for terminal state 0 is "up". Which statements are correct?

- (A) All actions have equal $Q$ in the absorbing terminal state.
- (B) `torch.argmax` returns the first maximal index on ties.
- (C) "Up" is uniquely optimal there.
- (D) The greedy action in a terminal state is irrelevant to the policy's value.
- (E) `torch.argmax` breaks ties at random.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) True: every action loops with reward 0.
- (B) True: deterministic, first occurrence.
- (C) False: all actions are equivalent.
- (D) True: the episode is over.
- (E) False.

</details>

## Part B — Environments: API, termination, truncation, batching (Q13–Q22)

**Q13 (single).** An episode of a balance task is stopped because it reached 200 steps, while the pole is still upright. This is

- (A) termination: the future return is 0
- (B) truncation: the state is not terminal and its future return is not 0
- (C) both
- (D) neither; it is an error

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** A time limit is an external cut-off; the MDP itself would continue.

- (A) Termination means the MDP reached a true terminal state (pole fell).
- (C) The two are mutually exclusive in our environments (`truncated = time_limit & ~terminated`).
- (D) Time limits are normal and must be handled by bootstrapping.

</details>

**Q14 (multiple — select all that apply).** For a TD target at a transition that ended by *truncation*, which are correct?

- (A) $y=r+\gamma V(s_{\text{final}})$, using the last observation of the finished episode.
- (B) $y=r$.
- (C) $y=r+\gamma V(s_{\text{reset}})$ using the first observation of the next episode.
- (D) Equivalent trick: add $\gamma V(s_{\text{final}})$ to $r$ and then treat the step as done.
- (E) If the observation contains the remaining time, treating the time limit as terminal is correct.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, D, E.**

- (A) True: the state is not terminal, so bootstrap from its value.
- (B) False: that is the truncation-as-termination bias (section 22.9.1 gives 3.47 instead of 10).
- (C) False: the reset observation belongs to a different episode.
- (D) True: Exercise 22.12 proves it gives identical advantages.
- (E) True: then "time is up" is part of the state and genuinely terminal (Pardo et al., 2018).

</details>

**Q15 (single).** In our batched environments, `step` returns `final_obs`. What is it for?

- (A) To render the environment.
- (B) It is the true successor $s'$ of a transition that ended an episode, needed because the returned `obs` has already been reset.
- (C) It is the observation after two steps.
- (D) It is used to seed the generator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Auto-reset replaces finished copies' state before `step` returns; `final_obs` preserves the last real state for bootstrapping and for the replay buffer.

- (A) Nothing in the chapter renders.
- (C) There is no two-step look-ahead.
- (D) Seeding is done once at construction.

</details>

**Q16 (multiple — select all that apply).** Why does each environment own a `torch.Generator`?

- (A) Environment randomness becomes reproducible from its own seed.
- (B) Changing the network (which consumes the global RNG) no longer changes the environment's random starts.
- (C) It makes the environment run on the GPU.
- (D) Separate train and evaluation environments can use different seeds.
- (E) It is required by `torch.distributions`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) True.
- (B) True: with a shared global stream, adding one parameter to the network shifts every subsequent environment draw.
- (C) False: a generator lives on a device but does not move computation.
- (D) True: a common evaluation protocol.
- (E) False: distributions use the global RNG unless you sample otherwise.

</details>

**Q17 (single).** The random policy on our CartPole survives on average about

- (A) 2 steps
- (B) 22 steps
- (C) 100 steps
- (D) 200 steps

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Section 22.2 measured `22.2` over 1000 copies (min 8, max 125).

- (A) is far too short: the pole needs several steps to tip 12°.
- (C) and (D) are only reached by learned or hand-designed controllers; the PD rule gets 200.

</details>

**Q18 (multiple — select all that apply).** Why does the chapter run baselines (random and PD controllers) before any training?

- (A) To bracket the achievable score.
- (B) To detect bugs: an agent that cannot beat a two-line controller is probably broken.
- (C) Because PPO uses them as initialization.
- (D) To check that the environment itself behaves as expected.
- (E) To estimate $\gamma$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) True: random gives 22.2, PD gives 200.
- (B) True: baselines turn "it learns slowly" into "it is worse than trivial", which is a bug report.
- (C) False: nothing is initialized from them.
- (D) True: a PD rule that survives 200 steps confirms the dynamics and termination logic.
- (E) False: $\gamma$ is chosen, not estimated.

</details>

**Q19 (multiple — select all that apply).** Which are advantages of writing environments as batched tensor code?

- (A) One `step` call advances $N$ copies, removing Python per-copy overhead.
- (B) Rollouts come out as `(T, N)` tensors ready for vectorized return and advantage computation.
- (C) It guarantees that RL converges.
- (D) The same code can run on an accelerator if all tensors are moved there.
- (E) It removes the need to handle episode boundaries.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) False: batching changes speed, not convergence guarantees.
- (E) False: copies finish at different times, so masks and auto-reset are still needed.

</details>

**Q20 (single).** Inside a batched `step`, how should only the finished copies be reset?

- (A) A Python `for` loop over all copies with an `if`.
- (B) Masked assignment, e.g. `state[mask] = new_values` with `mask = terminated | truncated`.
- (C) Recreate the whole environment.
- (D) `state.zero_()`.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Boolean-mask indexing writes only the selected rows in one vectorized operation.

- (A) works but reintroduces the per-copy Python overhead batching removes.
- (C) resets the unfinished copies too.
- (D) resets everything, and to an invalid fixed state.

</details>

**Q21 (single).** In `VecCatch` with 7 rows, how many steps does every episode last?

- (A) 5
- (B) 6
- (C) 7
- (D) It varies

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The ball starts in row 0 and the episode ends when it reaches row 6: six steps; the code prints "all done after 6 steps: True".

- (A) and (C) are off by one.
- (D) Catch has a fixed horizon by construction.

</details>

**Q22 (multiple — select all that apply).** Which are good unit tests for a new environment?

- (A) Hand-written policies give the expected returns.
- (B) Observations stay within the documented ranges.
- (C) `terminated` and `truncated` are never both true.
- (D) The reward of a random policy equals the optimum.
- (E) The same seed reproduces the same trajectory.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) are standard checks.
- (D) is false in general; a random policy should be far from optimal (e.g. 0.20 catch rate vs 1.0).

</details>

## Part C — Policies with `torch.distributions` (Q23–Q34)

**Q23 (single).** What does this print?

```python
# no-check
import torch
from torch.distributions import Categorical
print(Categorical(logits=torch.zeros(4)).entropy().item())
```

- (A) 0.0
- (B) 1.3863
- (C) 2.0
- (D) 4.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Uniform over 4 actions: entropy $\ln4=1.3863$ nats.

- (A) is the entropy of a deterministic distribution.
- (C) is $\log_24$ in bits; PyTorch uses natural logs.
- (D) is the number of actions.

</details>

**Q24 (single).** For `Categorical(logits=z)`, the gradient of `log_prob(a)` with respect to `z` is

- (A) $\mathrm{softmax}(z)$
- (B) $\mathbf e_a-\mathrm{softmax}(z)$
- (C) $\mathbf e_a$
- (D) $-\log\mathrm{softmax}(z)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\partial(z_a-\log\sum_je^{z_j})/\partial z_k=\mathbb 1[k=a]-\mathrm{softmax}(z)_k$; section 22.3 prints it.

- (A) is missing the one-hot term and the sign.
- (C) ignores the normalizer.
- (D) is the negative log-probability vector, not a gradient.

</details>

**Q25 (single).** What are the shapes?

```python
# no-check
import torch
from torch.distributions import Categorical
a = Categorical(logits=torch.zeros(3)).sample((5,))
b = Categorical(logits=torch.zeros(2, 3)).sample((5,))
print(a.shape, b.shape)
```

- (A) `torch.Size([5]) torch.Size([5, 2])`
- (B) `torch.Size([5, 3]) torch.Size([5, 2, 3])`
- (C) `torch.Size([5]) torch.Size([2, 5])`
- (D) `torch.Size([1, 5]) torch.Size([5, 2])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Sample shape = `sample_shape + batch_shape + event_shape`; a categorical's event shape is `()`, so `(5,)` and `(5, 2)`.

- (B) treats the category dimension as part of the sample; samples are indices, not one-hot vectors.
- (C) puts the sample dimension last; it always comes first.
- (D) adds a spurious dimension.

</details>

**Q26 (multiple — select all that apply).** Why pass `logits=` rather than `probs=softmax(z)`?

- (A) `log_prob` is then computed with a stable log-softmax.
- (B) Very small probabilities do not underflow to 0 before the log is taken.
- (C) `probs=` is not accepted by `Categorical`.
- (D) It avoids an unnecessary softmax/log round trip.
- (E) `logits=` makes sampling deterministic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) False: `probs=` is accepted (and normalized: `probs=[0.2, 0.3]` becomes `[0.4, 0.6]`).
- (E) False: sampling is random either way.

</details>

**Q27 (single).** What is printed?

```python
# no-check
import torch
from torch.distributions import Normal
print(round(Normal(0.0, 1.0).log_prob(torch.tensor(0.0)).item(), 4))
```

- (A) 0.0
- (B) -0.9189
- (C) 0.3989
- (D) -1.4189

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\log\mathcal N(0;0,1)=-\tfrac12\ln(2\pi)=-0.9189$.

- (A) would be the log of density 1.
- (C) is the density $1/\sqrt{2\pi}$ itself, not its log.
- (D) is minus the entropy of the standard normal ($\tfrac12\ln(2\pi e)=1.4189$).

</details>

**Q28 (multiple — select all that apply).** About `Independent(Normal(mu, std), 1)` with `mu` of shape `(5, 2)`:

- (A) `batch_shape` is `(5,)` and `event_shape` is `(2,)`.
- (B) `log_prob(a)` returns shape `(5,)`.
- (C) `log_prob(a)` equals `Normal(mu, std).log_prob(a).sum(-1)`.
- (D) It models correlations between the two action dimensions.
- (E) Its `entropy()` is the sum of the per-dimension entropies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C) True: section 22.3 prints these and checks (C).
- (D) False: it is still a diagonal Gaussian; `Independent` only reinterprets a batch dimension as an event dimension.
- (E) True: entropies of independent components add.

</details>

**Q29 (single).** You mask illegal actions by setting their logits to `torch.finfo(torch.float32).min`. What is the gradient of `log_prob(legal_action)` with respect to the *original* logits of the masked actions?

- (A) Large and negative
- (B) Exactly zero
- (C) `nan`
- (D) Equal to their probability

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `masked_fill` replaces those entries with a constant, so no gradient flows back to them (section 22.3.2 prints zeros).

- (A) would happen only if the logits were masked by *subtracting* a large number.
- (C) can appear with hand-written $0\cdot(-\infty)$ entropies, not here.
- (D) Their probability is 0, and in any case `masked_fill` cuts the gradient path.

</details>

**Q30 (single).** Which call produces a sample that gradients can flow through into `mu`?

- (A) `Normal(mu, 1.0).sample()`
- (B) `Normal(mu, 1.0).rsample()`
- (C) `Categorical(logits=mu).sample()`
- (D) `Normal(mu, 1.0).sample().detach()`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `rsample` returns $\mu+\sigma\varepsilon$, a differentiable function of the parameters (`requires_grad=True`); `sample` is drawn under `no_grad` (`requires_grad=False`).

- (A) and (D) are not differentiable.
- (C) Discrete samples cannot be reparameterized; `Categorical.rsample` raises `NotImplementedError`.

</details>

**Q31 (multiple — select all that apply).** Which statements about the score-function and pathwise gradient estimators are true?

- (A) The score-function estimator needs only `log_prob` and works with a non-differentiable reward.
- (B) The pathwise estimator needs the objective to be differentiable in the sample.
- (C) Policy gradients through a black-box environment use the pathwise estimator.
- (D) SAC's actor loss $-Q_\phi(s,\tilde a_\theta(s))$ uses the pathwise estimator through the critic.
- (E) The pathwise estimator usually has lower variance when it applies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) True.
- (C) False: the environment is not differentiable, so REINFORCE/PPO use the score function.

</details>

**Q32 (single).** For $a=\tanh(u)$ with $u\sim\mathcal N(\mu,\sigma^2)$, the log-density of $a$ is

- (A) $\log\mathcal N(u)$
- (B) $\log\mathcal N(u)-\log(1-\tanh^2u)$
- (C) $\log\mathcal N(u)+\log(1-\tanh^2u)$
- (D) $\log\mathcal N(\tanh u)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Change of variables: $p_a(a)=p_u(u)\,|da/du|^{-1}$ and $da/du=1-\tanh^2u$.

- (A) ignores the Jacobian.
- (C) has the Jacobian term with the wrong sign.
- (D) evaluates the Gaussian at the wrong point and ignores the Jacobian.

</details>

**Q33 (single).** In `float32`, `torch.log(1 - torch.tanh(u)**2)` at $u=20$ returns

- (A) $-38.61$
- (B) $-\infty$
- (C) `nan`
- (D) 0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `tanh(20)` rounds to exactly 1, so the argument of the log is 0 (Exercise 22.7 prints `-inf`).

- (A) is the true value, obtained with the stable formula $2(\log2-u-\mathrm{softplus}(-2u))$.
- (C) would need $0/0$ or $\infty-\infty$.
- (D) would need $\tanh u=0$.

</details>

**Q34 (multiple — select all that apply).** Your continuous-action PPO clips actions to $[-1,1]$ before sending them to the environment. Which practices are correct?

- (A) Store the raw (unclipped) sample in the buffer.
- (B) Compute the stored `log_prob` on the raw sample.
- (C) Store the clipped action and recompute `log_prob` on it during the update.
- (D) Send the clipped action to the environment.
- (E) Clipping before storing has no effect on the ratio.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True: the ratio must compare log-probs of the *same* stored sample.
- (C) False: the clipped value was not what was sampled, so its log-density is inconsistent with the stored old log-prob.
- (E) False: it changes the log-probabilities whenever samples fall outside the bounds.

</details>

## Part D — Policy gradients and REINFORCE (Q35–Q48)

**Q35 (single).** Why does the environment's transition model disappear from $\nabla_\theta\log p_\theta(\tau)$?

- (A) Because it is deterministic.
- (B) Because $\log p_\theta(\tau)$ is a sum and only the $\log\pi_\theta$ terms depend on $\theta$.
- (C) Because PyTorch cannot differentiate it.
- (D) Because $\gamma<1$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\log p_\theta(\tau)=\log\rho_0+\sum\log\pi_\theta+\sum\log P$; the gradient kills the $\theta$-independent terms.

- (A) The argument holds for stochastic dynamics too.
- (C) Differentiability of the simulator is irrelevant to this step.
- (D) Discounting plays no role.

</details>

**Q36 (multiple — select all that apply).** Which modifications keep the policy-gradient estimator unbiased?

- (A) Replacing the total return by the reward-to-go $G_t$.
- (B) Subtracting a baseline $b(s_t)$.
- (C) Subtracting a baseline $b(s_t,a_t)$ that depends on the action taken.
- (D) Subtracting the batch average return as a constant baseline.
- (E) Adding independent zero-mean noise to the gradient estimate.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) True: past rewards contribute zero-mean terms by causality.
- (B) True: $\mathbb E_{a}[b(s)\nabla\log\pi(a\mid s)]=0$.
- (C) False in general: an action-dependent baseline changes the expectation unless corrected.
- (D) True up to a tiny $O(1/N)$ effect from using the same samples; standard practice.
- (E) True for unbiasedness: the expectation is unchanged (but the variance grows, so it is a bad idea).

</details>

**Q37 (single).** In section 22.4.2, adding the baseline $b=J$ reduced the total per-sample variance of the bandit gradient estimate from 2.676 to about

- (A) 2.4
- (B) 1.3
- (C) 0.26
- (D) 0.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The code prints `0.256`, a ten-fold reduction, while the mean stays at the exact gradient.

- (A) and (B) understate the effect.
- (D) A baseline cannot remove all variance: the score term itself is random.

</details>

**Q38 (multiple — select all that apply).** About the REINFORCE surrogate loss $\mathcal L=-\frac1N\sum\log\pi_\theta(a\mid s)\hat A$:

- (A) Its gradient equals (minus) the policy-gradient estimate.
- (B) Its value is the negative expected return.
- (C) Its value can rise while the policy improves.
- (D) $\hat A$ must be treated as a constant.
- (E) It should be plotted as the learning curve.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) True: that is its only purpose.
- (B) False: the expected return is not computed by this expression.
- (C) True: its value depends on the sampled actions and advantages of each batch, not on performance.
- (D) True: detached, or computed from rewards only.
- (E) False: plot episode returns instead.

</details>

**Q39 (single).** What is the output?

```python
# no-check
import torch
x = torch.tensor([1.0, 2.0, 3.0])
print(x.flip(0).cumsum(0).flip(0))
```

- (A) `tensor([1., 3., 6.])`
- (B) `tensor([6., 5., 3.])`
- (C) `tensor([3., 5., 6.])`
- (D) `tensor([6., 3., 1.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Reverse, cumulative sum ([3, 5, 6]), reverse again: the reward-to-go with $\gamma=1$ ($6=1+2+3$, $5=2+3$, $3$).

- (A) is the forward cumulative sum.
- (C) is the intermediate result before the second flip.
- (D) is the forward cumsum reversed.

</details>

**Q40 (multiple — select all that apply).** In batched REINFORCE (section 22.4.4), why is the `alive` mask needed?

- (A) Finished copies are auto-reset and keep producing rewards that belong to a different episode.
- (B) Their log-probabilities would otherwise enter the loss.
- (C) To compute the average over *valid* steps only.
- (D) To make the policy deterministic.
- (E) Because `Categorical` cannot sample for finished copies.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) True: rewards are multiplied by `alive`, advantages by `M`, and the loss is divided by `M.sum()`.
- (D) The mask has nothing to do with determinism.
- (E) Sampling works for every row; we just ignore the invalid ones.

</details>

**Q41 (single).** In the masked-return computation, the line `run = r[t] + gamma * (1.0 - done[t]) * run` ensures that

- (A) rewards of the next episode do not leak into the return of the previous one
- (B) the return is always positive
- (C) the discount is applied twice
- (D) terminal rewards are dropped

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** At a step where an episode ends, the future part is zeroed, so $G_t=r_t$ there (section 22.4.3: $G_2=r_2$ for env 0).

- (B) Sign is unaffected.
- (C) Discount is applied once per step.
- (D) The terminal reward $r_t$ is kept; only the future is cut.

</details>

**Q42 (single).** A student writes `A = G - b` where `b = value_net(obs)` and uses `loss = -(logp * A).mean()`. What is wrong?

- (A) Nothing.
- (B) `b` must be detached in the policy loss; otherwise the policy loss also trains the value network (in a harmful direction).
- (C) `G` must have `requires_grad=True`.
- (D) `logp` must be detached.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The advantage must be a constant in the surrogate; use `A = (G - b).detach()` and train the critic with its own regression loss.

- (A) The gradient would flow into the critic through `A`.
- (C) Returns are data; they need no gradient.
- (D) Detaching `logp` would remove the policy gradient entirely.

</details>

**Q43 (multiple — select all that apply).** Why normalize advantages (subtract mean, divide by std) per batch?

- (A) It makes the step size less sensitive to the reward scale.
- (B) Subtracting the batch mean acts as an extra baseline.
- (C) It makes the estimator exactly unbiased.
- (D) It stabilizes training across tasks with very different reward magnitudes.
- (E) It is required for the policy-gradient theorem to hold.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) Normalization introduces a small bias (the std depends on the same samples); it is accepted for stability.
- (E) The theorem holds without it.

</details>

**Q44 (single).** In Worked example 22.3 (two-step chain), using the *immediate* reward instead of reward-to-go leaves the step-1 probability of the good action at

- (A) 0.995
- (B) 0.618
- (C) 0.5
- (D) 0.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** With immediate rewards the step-1 advantage $r_1-\bar r_1$ is identically zero, so the zero-initialized logits never change.

- (A) is the reward-to-go result.
- (B) is where the *irrelevant* step-2 probability drifted in the buggy run.
- (D) Without any gradient the probability cannot move to 0.

</details>

**Q45 (multiple — select all that apply).** Which observations from Worked example 22.1 (exact gradients through `linalg.solve`) are correct?

- (A) Autograd and the policy-gradient theorem agree to machine precision.
- (B) The gradient for state $s$ is scaled by its discounted visitation $d^\pi(s)$.
- (C) Exact gradient ascent reached the optimum exactly after 10 steps.
- (D) Convergence slows near the optimum as the softmax saturates.
- (E) The example needs a known model $P$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A) True: difference `4.16e-16`.
- (B) True: $\nabla_{\theta_{s,a}}J=d^\pi(s)\pi(a\mid s)A^\pi(s,a)$.
- (C) False: after 10 steps $J=5.954$ versus $J^*=6.506$; even after 300 steps it is 6.492.
- (D) True.
- (E) True: it differentiates through $(I-\gamma P_\pi)^{-1}$.

</details>

**Q46 (single).** Most implementations drop the factor $\gamma^t$ in $\sum_t\gamma^tG_t\nabla\log\pi$. Consequently,

- (A) the update is exactly the gradient of the discounted objective
- (B) the update is no longer exactly the gradient of the discounted objective, but works well in practice
- (C) the update becomes the gradient of the average-reward objective exactly
- (D) the update diverges

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Analysed by Thomas (2014) and Nota and Thomas (2020): the common estimator is not a gradient of any objective in general, yet it is the practical default.

- (A) contradicts the analysis.
- (C) It is not exactly the average-reward gradient either.
- (D) It is widely used successfully.

</details>

**Q47 (single).** REINFORCE on CartPole in section 22.4.4 reached the maximum length 200 after about how many iterations of 16 episodes?

- (A) 5
- (B) 60
- (C) 600
- (D) Never

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The printed mean length is 200.0 at iteration 60 (about 1000 episodes).

- (A) At iteration 10 the mean was only 60.
- (C) Far more than needed here.
- (D) It did solve the task.

</details>

**Q48 (multiple — select all that apply).** Which are valid reasons why REINFORCE has high variance?

- (A) Monte Carlo returns sum many random rewards.
- (B) Every action in an episode is credited with all later rewards, most of which it did not cause.
- (C) It uses a target network.
- (D) Without a baseline, all returns being positive pushes up the probability of every sampled action.
- (E) It bootstraps from a learned value function.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) REINFORCE has no target network.
- (E) It does *not* bootstrap; bootstrapping is what actor-critic methods add to reduce variance.

</details>

## Part E — Q-learning and DQN (Q49–Q62)

**Q49 (single).** The tabular Q-learning update is

- (A) $Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$
- (B) $Q(s,a)\leftarrow r+\gamma Q(s',a')$ with the action taken next
- (C) $Q(s,a)\leftarrow\max_aQ(s,a)$
- (D) $Q(s,a)\leftarrow Q(s,a)-\alpha\nabla\log\pi(a\mid s)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** A step towards the Bellman optimality target (zero future at terminals).

- (B) is (a full-step version of) SARSA's on-policy target.
- (C) is meaningless as an update.
- (D) mixes in a policy-gradient term.

</details>

**Q50 (multiple — select all that apply).** In the cliff-walking exercise with $\epsilon=0.1$:

- (A) Q-learning's greedy path runs along the cliff edge.
- (B) SARSA learns a safer, longer path.
- (C) Q-learning has the better average return *during* training.
- (D) SARSA's target uses the action actually taken next.
- (E) Both learn identical Q-tables.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A) True: 9 moves.
- (B) True: 13 moves along the top row in our run.
- (C) False: Q-learning falls off often while exploring (−34.1 vs −26.9).
- (D) True.
- (E) False: they converge to the values of different policies.

</details>

**Q51 (single).** What does this print?

```python
# no-check
import torch
q = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
a = torch.tensor([1, 0])
print(q.gather(1, a[:, None]).squeeze(1))
```

- (A) `tensor([1., 3.])`
- (B) `tensor([2., 3.])`
- (C) `tensor([2., 0.])`
- (D) RuntimeError

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Row 0 takes column 1 (2.0), row 1 takes column 0 (3.0).

- (A) takes column 0 in both rows.
- (C) takes column 1 in both rows.
- (D) The index has the right number of dimensions thanks to `a[:, None]`.

</details>

**Q52 (single).** And `q.gather(1, a)` with the 1-D `a` from Q51?

- (A) Same result as Q51.
- (B) `RuntimeError: Index tensor must have the same number of dimensions as input tensor`
- (C) A `(2, 2)` tensor.
- (D) `tensor([2.])`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** `gather` requires `index.dim() == input.dim()`.

- (A), (C), (D) No broadcasting is performed by `gather`; it raises.

</details>

**Q53 (multiple — select all that apply).** Which problems does each DQN ingredient address?

- (A) Replay buffer — correlated consecutive samples and poor data reuse.
- (B) Target network — a regression target that moves with every update.
- (C) Huber loss — huge gradients from rare large TD errors.
- (D) $\epsilon$-greedy — overestimation bias of the max.
- (E) Double DQN — overestimation bias of the max.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) $\epsilon$-greedy provides exploration; it does not correct overestimation.

</details>

**Q54 (single).** What is `F.smooth_l1_loss(torch.tensor([3.0]), torch.tensor([0.0]))`?

- (A) 4.5
- (B) 3.0
- (C) 2.5
- (D) 9.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** With the default `beta=1`, errors $|x|\ge1$ give $|x|-0.5=2.5$.

- (A) is $\tfrac12x^2$, the quadratic branch applied outside its range.
- (B) is the plain L1 loss.
- (D) is the squared error.

</details>

**Q55 (multiple — select all that apply).** Why is the DQN target $y=r+\gamma(1-d)\max Q_{\bar\phi}(s',\cdot)$ computed under `torch.no_grad()`?

- (A) We regress $Q_\phi(s,a)$ towards $y$; $y$ plays the role of a label.
- (B) Letting gradients flow into $y$ turns the method into a different algorithm (residual gradient).
- (C) With Double DQN, the online network appears in the target; without `no_grad` the loss would also update it through the target path.
- (D) Because `max` is not differentiable.
- (E) It avoids building an unnecessary autograd graph.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) False: `max` is differentiable almost everywhere (the gradient goes to the argmax entry).

</details>

**Q56 (single).** For 10 actions whose true values are all 0 and unit-variance Gaussian estimation noise, the expected value of $\max_a\hat Q(a)$ is about

- (A) 0
- (B) 0.56
- (C) 1.54
- (D) 3.16

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** The expected maximum of 10 standard normals is about 1.54 (the chapter prints 1.536), illustrating overestimation.

- (A) is the truth, achieved by the double estimator.
- (B) is the expected maximum of *two* standard normals ($1/\sqrt\pi$).
- (D) is $\sqrt{10}$, unrelated.

</details>

**Q57 (single).** Batch: $r=(1,0)$, $d=(0,1)$, $\gamma=0.9$, online $Q(s')=[[1,3],[2,0]]$, target $Q(s')=[[2,1],[5,4]]$. The Double DQN targets are

- (A) `[2.8, 0.0]`
- (B) `[1.9, 0.0]`
- (C) `[3.7, 4.5]`
- (D) `[1.9, 4.5]`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Online argmax for sample 1 is action 1; target value there is 1, so $1+0.9\cdot1=1.9$; sample 2 is terminal, so 0.

- (A) is the vanilla DQN target.
- (C) and (D) ignore the terminal flag for sample 2 (and (C) uses the online max).

</details>

**Q58 (multiple — select all that apply).** When an episode ends inside a batched environment with auto-reset, what must be stored in the replay buffer for that transition?

- (A) $s'$ = the `final_obs` of the finished episode.
- (B) $s'$ = the reset observation returned by `step`.
- (C) $d$ = the *terminated* flag (not truncated) for the bootstrap mask.
- (D) The action that was executed.
- (E) The epsilon value, which is required to compute the target.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A), (C), (D) True.
- (B) is wrong: it belongs to the next episode.
- (E) Q-learning targets do not depend on the behaviour policy's $\epsilon$.

</details>

**Q59 (single).** On Catch (7 rows, reward at the 6th step, $\gamma=0.99$), the true value of the start state under the optimal policy is

- (A) 1.0
- (B) $0.99^5\approx0.951$
- (C) $0.99^6\approx0.941$
- (D) 6.0

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The reward arrives on the 6th step, i.e. it is discounted 5 times.

- (A) ignores discounting.
- (C) discounts once too often.
- (D) treats every step as rewarding.

</details>

**Q60 (single).** In the chapter's run, vanilla DQN reported mean $\max_aQ(s_0,a)=1.015$ while the truth is 0.951. The best explanation is

- (A) a bug in the environment
- (B) overestimation bias from the max operator; Double DQN gave 0.981, closer to the truth
- (C) the Huber loss
- (D) the learning rate being too small

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The value exceeds the maximum achievable return, which is the signature of max-operator bias; the double estimator reduces it.

- (A) Both agents catch every ball; the environment is fine.
- (C) Huber changes the loss shape, not the sign of the bias.
- (D) A small learning rate would under-, not over-estimate.

</details>

**Q61 (multiple — select all that apply).** Which are valid target-network update schemes?

- (A) Hard copy every $C$ steps with `qt.load_state_dict(q.state_dict())`.
- (B) Polyak averaging $\bar\phi\leftarrow\tau\phi+(1-\tau)\bar\phi$ with small $\tau$.
- (C) Polyak averaging implemented with `torch._foreach_mul_` and `torch._foreach_add_` under `no_grad`.
- (D) Backpropagating the TD loss into the target network every step.
- (E) Never updating the target network.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C.**

- (A), (B), (C) True (section 22.10 shows (C)).
- (D) defeats the purpose of a slowly moving target.
- (E) The target would stay at the random initialization forever.

</details>

**Q62 (single).** With $\epsilon=0.3$ and 4 actions, how often does a batched $\epsilon$-greedy pick the greedy action?

- (A) 0.70
- (B) 0.775
- (C) 0.925
- (D) 0.30

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1-\epsilon+\epsilon/K=0.7+0.075=0.775$ (Exercise 22.3 measured 0.7746).

- (A) forgets that random actions can also be the greedy one.
- (C) and (D) do not follow from the formula.

</details>

## Part F — Actor-critic methods and GAE (Q63–Q74)

**Q63 (single).** The one-step TD error is

- (A) $r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)$
- (B) $G_t-V(s_t)$
- (C) $r_t-V(s_t)$
- (D) $V(s_{t+1})-V(s_t)$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.**

- (B) is the Monte Carlo advantage (GAE with $\lambda=1$).
- (C) ignores the future.
- (D) ignores the reward.

</details>

**Q64 (multiple — select all that apply).** About GAE$(\gamma,\lambda)$:

- (A) $\lambda=0$ gives the one-step TD error.
- (B) $\lambda=1$ gives $G_t-V(s_t)$ (with bootstrapping at the end of the rollout).
- (C) Larger $\lambda$ means lower variance and higher bias.
- (D) It is computed backwards: $\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}$.
- (E) The critic's regression target is $\hat A_t+V(s_t)$.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) True, all verified numerically in section 22.6.2.
- (C) is reversed: larger $\lambda$ uses more real rewards, so *higher* variance and *lower* bias.

</details>

**Q65 (single).** Why does $\lambda=1$ GAE equal the Monte Carlo advantage?

- (A) Because the TD errors telescope: $\sum_l\gamma^l\delta_{t+l}=G_t-V(s_t)$.
- (B) Because $V=0$ when $\lambda=1$.
- (C) Because the discount disappears.
- (D) It does not.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** Each $\gamma^{l+1}V(s_{t+l+1})$ in $\delta_{t+l}$ cancels the $-\gamma^{l+1}V(s_{t+l+1})$ of the next term, leaving the discounted rewards minus $V(s_t)$.

- (B) $V$ is unchanged by $\lambda$.
- (C) $\gamma$ still discounts.
- (D) The chapter's check prints `True`.

</details>

**Q66 (multiple — select all that apply).** In A2C's loss $-\log\pi\,\hat A.\mathrm{detach}()+c_v\hat A^2-c_e\mathcal H$:

- (A) The advantage is detached in the policy term.
- (B) The value term is *not* detached; it trains the critic.
- (C) The entropy bonus discourages premature collapse to a deterministic policy.
- (D) Detaching the advantage in the value term too would still train the critic.
- (E) The entropy term is subtracted because we maximize entropy while minimizing the loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) False: a fully detached $\hat A^2$ has zero gradient, so the critic would never learn.

</details>

**Q67 (multiple — select all that apply).** In section 22.6.3, the A2C learning curve is noisy and non-monotone (64, 110, 144, 145, 129, 122, 172). Which explanations or remedies are consistent with the chapter?

- (A) Each batch is used for exactly one gradient step, and a single bad step can undo progress.
- (B) PPO's clipped multi-epoch updates address this.
- (C) CartPole is non-Markovian.
- (D) Averaging over several seeds is needed before concluding anything about the dip.
- (E) The GAE implementation is wrong.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B) True: stated in the chapter.
- (C) False: the CartPole state is Markov.
- (D) True: one seed is an anecdote.
- (E) False: this A2C uses plain $n$-step returns, and GAE was verified separately.

</details>

**Q68 (single).** A batch of $n=16$ steps from $N=16$ environments contains how many transitions?

- (A) 32
- (B) 256
- (C) 16
- (D) 4096

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $16\times16=256$.

- (A) adds instead of multiplying.
- (C) counts only one dimension.
- (D) is $16^3$.

</details>

**Q69 (multiple — select all that apply).** Which statements about $n$-step returns $G^{(n)}_t=\sum_{k<n}\gamma^kr_{t+k}+\gamma^nV(s_{t+n})$ are true?

- (A) $n=1$ gives the TD target.
- (B) $n\ge$ episode length gives the Monte Carlo return.
- (C) Larger $n$ reduces bias from an imperfect $V$.
- (D) Larger $n$ always reduces variance.
- (E) The sum must stop early at a terminal state.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True (Exercise 22.4).
- (D) False: more random rewards means *more* variance.

</details>

**Q70 (single).** A critic's explained variance is $-3.0$. This means

- (A) the critic is perfect
- (B) the critic is no better than a constant
- (C) the critic is worse than predicting the mean return — likely a bug (e.g. sign or shape error)
- (D) the returns are constant

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Exercise 22.10: predicting $-G$ gives $1-\mathrm{Var}[2G]/\mathrm{Var}[G]=-3$.

- (A) would be 1.
- (B) would be 0.
- (D) Constant returns make the quantity undefined (division by zero).

</details>

**Q71 (single).** In A2C, the actor and critic share a body. Which risk does this create?

- (A) None.
- (B) If returns are large, the value loss can dominate the shared features and hurt the policy; normalize returns or use separate networks.
- (C) The policy becomes deterministic.
- (D) Gradients cannot flow into the body.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Sharing has a known scale-interference risk.
- (C) Unrelated.
- (D) Both heads backpropagate into the shared body.

</details>

**Q72 (multiple — select all that apply).** Where can the "bootstrap from $V(s_{\text{final}})$ at truncation" logic live?

- (A) Add $\gamma V(s_{\text{final}})$ to the reward of the truncated step and set done $=1$.
- (B) Use separate `terminated`/`truncated` arrays and a `final_values` tensor in GAE.
- (C) Ignore it and set done $=0$ at truncation, so GAE continues into the next episode.
- (D) Store truncation as a terminal transition with zero future.
- (E) Include the remaining time in the observation and treat the limit as terminal.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, E.**

- (A), (B) True and equivalent (Exercise 22.12).
- (C) False: the advantage would mix two episodes.
- (D) False: that is the truncation bias.
- (E) True: then the limit is part of the state.

</details>

**Q73 (single).** In the GAE function, `ret = adv + values` is used as

- (A) the policy loss
- (B) the regression target for the critic
- (C) the importance ratio
- (D) the reward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\hat A_t+V(s_t)$ is a $\lambda$-return estimate of $V(s_t)$.

- (A), (C), (D) It is none of these.

</details>

**Q74 (single).** Which quantity estimated by actor-critic methods has zero mean under the policy at every state?

- (A) $V^\pi(s)$
- (B) $A^\pi(s,a)$ averaged over $a\sim\pi$
- (C) $Q^\pi(s,a)$ averaged over $a\sim\pi$
- (D) The reward

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\mathbb E_{a\sim\pi}[Q^\pi(s,a)-V^\pi(s)]=V^\pi(s)-V^\pi(s)=0$.

- (A) and (C) equal $V^\pi(s)$, generally non-zero.
- (D) Rewards have no such property.

</details>

## Part G — Proximal Policy Optimization (Q75–Q86)

**Q75 (single).** With ratio $\rho=1.5$, $\hat A=2$ and $\epsilon=0.2$, the per-sample clipped objective $\min(\rho\hat A,\mathrm{clip}(\rho,0.8,1.2)\hat A)$ equals

- (A) 3.0
- (B) 2.4
- (C) 2.0
- (D) 1.6

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $\min(3.0,1.2\cdot2)=2.4$.

- (A) is the unclipped term.
- (C) is $\hat A$ alone.
- (D) uses $1-\epsilon$.

</details>

**Q76 (multiple — select all that apply).** For one sample with $\hat A=+1$, $\epsilon=0.2$, the gradient of $L^{\mathrm{CLIP}}$ with respect to $\log\pi$ is zero when the ratio is

- (A) 0.5
- (B) 1.0
- (C) 1.3
- (D) 2.0
- (E) 1.1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C, D.** For $\hat A>0$ the objective is flat once $\rho>1+\epsilon=1.2$ (Exercise 22.8 prints 0.0 at 1.3).

- (A) Gradient $0.5$: the min picks the unclipped term, so the policy can undo making a good action less likely.
- (B) Gradient 1.0.
- (E) 1.1 is inside the trust region: gradient 1.1.

</details>

**Q77 (single).** Why must the old log-probabilities be stored at collection time rather than recomputed inside the update loop?

- (A) To save compute only.
- (B) If recomputed with the current parameters, $\rho\equiv1$ and the clip never activates; PPO degenerates into repeated vanilla policy-gradient steps on stale data.
- (C) Because `log_prob` cannot be called twice.
- (D) Because the environment changes.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.**

- (A) Compute is not the issue.
- (C) It can be called any number of times.
- (D) The stored data do not change.

</details>

**Q78 (single).** What does $(\rho-1)-\log\rho$ evaluate to at $\rho=2$?

- (A) 0
- (B) 0.307
- (C) 1.0
- (D) $-0.693$

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $1-\ln2=0.3069$. This is the non-negative approximate-KL estimator used for PPO diagnostics.

- (A) is its value at $\rho=1$.
- (C) is $\rho-1$ alone.
- (D) is $-\ln2$, which would make the estimate negative.

</details>

**Q79 (multiple — select all that apply).** Which are standard PPO implementation details discussed in the chapter?

- (A) Orthogonal initialization with a small gain on the policy head.
- (B) Advantage normalization per minibatch.
- (C) Global gradient-norm clipping (e.g. 0.5).
- (D) A replay buffer of millions of old transitions.
- (E) Monitoring approximate KL and clip fraction.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) PPO is on-policy: data are discarded after a few epochs.

</details>

**Q80 (single).** In the chapter's PPO run, approximate KL jumped to 0.0307 and clip fraction to 0.200 at iteration 30. The right interpretation is

- (A) a bug: KL must always be below 0.01
- (B) the policy made a larger move in that iteration; the clip limited it and training recovered
- (C) the environment changed
- (D) the critic diverged

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Values around 0.03 and 0.2 are still within the typical range; the run reached and kept length 200.

- (A) No such hard rule; early-stopping thresholds are often 0.02–0.05.
- (C) The environment is fixed.
- (D) The returns kept improving.

</details>

**Q81 (multiple — select all that apply).** Why can the KL between successive PPO policies still become large?

- (A) The clip only zeroes the gradient of samples already outside $[1-\epsilon,1+\epsilon]$; the others keep pushing.
- (B) Many epochs over the same batch accumulate many small moves.
- (C) A large learning rate can overshoot within a single minibatch step.
- (D) KL is undefined for categorical distributions.
- (E) The clip bounds the ratio only on the sampled actions, not the whole distribution.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True — hence KL-based early stopping as a safety net.
- (D) False: KL between categoricals is well defined (e.g. 0.5108 between [0.5, 0.5] and [0.9, 0.1]).

</details>

**Q82 (multiple — select all that apply).** Why use `torch.no_grad()` during rollout collection in PPO?

- (A) To avoid building and storing the autograd graph of the whole rollout.
- (B) Because the stored log-probs must be constants.
- (C) Because sampling requires it.
- (D) To avoid accidentally backpropagating through the rollout in the first update.
- (E) To make the environment deterministic.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) Sampling works with or without it.
- (E) Unrelated.

</details>

**Q83 (single).** TRPO and PPO both aim to

- (A) maximize a surrogate objective while keeping the new policy close to the old one
- (B) learn a Q-function with a replay buffer
- (C) remove the need for advantage estimates
- (D) differentiate through the environment

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** TRPO with an explicit KL constraint, PPO with clipping.

- (B) describes DQN.
- (C) Both need advantages.
- (D) Neither does.

</details>

**Q84 (single).** PPO with $N=16$, $T=64$, minibatch size 256 and 4 epochs performs how many gradient steps per iteration?

- (A) 4
- (B) 16
- (C) 64
- (D) 1024

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** $16\cdot64=1024$ samples / 256 = 4 minibatches per epoch, times 4 epochs = 16.

- (A) counts epochs only.
- (C) and (D) confuse samples with steps.

</details>

**Q85 (multiple — select all that apply).** In the PPO importance ratio $\rho=\pi_\theta(a\mid s)/\pi_{\text{old}}(a\mid s)$, which computations are correct?

- (A) `ratio = (logp_new - logp_old).exp()`
- (B) `ratio = logp_new / logp_old`
- (C) `ratio = d_new.probs.gather(1, a[:, None]).squeeze(1) / d_old_probs_of_a`
- (D) For a diagonal Gaussian, `logp` must be summed over action dimensions first.
- (E) `ratio = (logp_new - logp_old)`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, C, D.**

- (A) The stable standard form.
- (B) Divides log-probabilities, which is meaningless.
- (C) Mathematically correct, though less stable than (A) for tiny probabilities.
- (D) True: otherwise you clip per-dimension ratios.
- (E) That is the log-ratio, not the ratio.

</details>

**Q86 (single).** Normalizing advantages over minibatches of size 2 is a bad idea because

- (A) the result is always zero
- (B) the mean and standard deviation of two numbers are extremely noisy, so normalized advantages become essentially $\pm0.71$ regardless of their actual values
- (C) it is slower
- (D) PyTorch forbids it

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Two values $x_1,x_2$ normalized by mean and (unbiased) std always become $\pm1/\sqrt2$: all magnitude information is lost.

- (A) Not zero, but sign-only.
- (C) Speed is irrelevant.
- (D) It is allowed.

</details>

## Part H — Continuous control and RL in practice (Q87–Q100)

**Q87 (single).** In the point-mass example the policy's `log_std` is

- (A) a second network head that depends on the state
- (B) a state-independent `nn.Parameter` initialized to $-0.5$
- (C) fixed at 0
- (D) annealed by a schedule

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The PPO default; in the run its exponential went from about 0.61 to 0.79.

- (A) is the SAC-style alternative, not used here.
- (C) and (D) are not what the code does.

</details>

**Q88 (multiple — select all that apply).** How should a learned continuous policy be evaluated for reporting?

- (A) With the deterministic mean action (stated explicitly).
- (B) On a separate environment instance with its own seed.
- (C) With the training environment's running statistics frozen.
- (D) By the surrogate loss value.
- (E) Against simple baselines such as zero force.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) The surrogate loss is not a performance measure.

</details>

**Q89 (single).** In section 22.8, the trained policy's mean action at $(x,v)=(0.2,0)$ was $-0.204$ and at $(-0.2,0)$ was $0.432$. This indicates

- (A) a policy that pushes the particle away from the origin
- (B) restoring feedback ($a$ decreases with $x$) plus a positive offset that more training would remove
- (C) a random policy
- (D) a policy that ignores the position

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The slope has the restoring sign; the asymmetry is an offset of about $+0.1$.

- (A) The signs push towards the origin.
- (C) Evaluation return $-12.8$ vs $-63.1$ for zero force rules this out.
- (D) The action clearly depends on $x$.

</details>

**Q90 (single).** One state, reward 1 every step, $\gamma=0.9$, episodes cut every 5 steps, and truncation treated as termination. The biased TD fixed point is

- (A) 10
- (B) $1/(1-0.8\gamma)\approx3.57$
- (C) 5
- (D) 1

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Four of five targets are $1+\gamma V$, one is $1$: $V=0.8(1+\gamma V)+0.2$, so $V=1/(1-0.72)=3.571$.

- (A) is the correct value with bootstrapping.
- (C) is the undiscounted episode length.
- (D) is a single reward.

</details>

**Q91 (multiple — select all that apply).** About the `RunningNorm` module:

- (A) Its statistics are registered as buffers, so they are saved in `state_dict`.
- (B) It accumulates in `float64` for stability.
- (C) It combines batch statistics with the parallel (Chan et al.) update.
- (D) Its statistics should keep updating during evaluation.
- (E) Its streaming mean matched the exact mean to every printed digit.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) True.
- (D) Freeze them at evaluation, otherwise evaluation data change the agent.

</details>

**Q92 (single).** What shape does `(values - returns)` have when `values` is `(4, 1)` and `returns` is `(4,)`?

- (A) `(4,)`
- (B) `(4, 1)`
- (C) `(4, 4)`
- (D) RuntimeError

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: C.** Broadcasting `(4,1)` against `(4,)` gives `(4,4)` — silently. The chapter's loss came out as 2.8257 instead of 3.7137.

- (A) and (B) are what you intended.
- (D) No error: shapes are broadcast-compatible.

</details>

**Q93 (multiple — select all that apply).** Why not shift all rewards by a constant (e.g. subtract the mean reward) in an episodic task with termination?

- (A) Adding a constant to every reward changes the incentive to end or prolong episodes.
- (B) With a positive constant the agent may avoid terminating; with a negative one it may rush to terminate.
- (C) It is always harmless.
- (D) Scaling by a positive constant (not shifting) preserves the optimal policy.
- (E) Shifting changes the optimal policy only in continuing tasks.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D.**

- (A), (B), (D) True.
- (C) False for the reasons above.
- (E) Reversed: in continuing tasks without termination a shift changes every value by the same constant $c/(1-\gamma)$ and leaves the policy unchanged; the harm is in episodic tasks.

</details>

**Q94 (single).** Henderson et al. (2018) showed that

- (A) RL results are robust to the choice of random seed
- (B) two sets of runs of the *same* algorithm with different seeds can look like significantly different algorithms
- (C) PPO always beats DQN
- (D) more seeds are unnecessary with large networks

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** Hence many seeds and confidence intervals.

- (A) is the opposite.
- (C) and (D) are not their findings.

</details>

**Q95 (multiple — select all that apply).** Which quantities should a PPO training log contain?

- (A) Episode return and length.
- (B) Policy entropy.
- (C) Approximate KL and clip fraction.
- (D) Explained variance of the critic.
- (E) Only the total loss.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A)–(D) True.
- (E) The total loss mixes policy, value and entropy terms and is nearly uninformative alone.

</details>

**Q96 (multiple — select all that apply).** Entropy collapses to almost zero within the first few iterations and returns stop improving. Which actions are reasonable?

- (A) Increase the entropy coefficient.
- (B) Lower the learning rate.
- (C) Check the advantage scale (e.g. unnormalized huge advantages).
- (D) Reduce exploration further.
- (E) Check the policy-head initialization (a small gain gives a near-uniform start).

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, E.**

- (A), (B), (C), (E) all counter premature convergence to a deterministic policy.
- (D) Collapsed entropy already means too little exploration.

</details>

**Q97 (multiple — select all that apply).** Which are correct statements about SAC and TD3 (section 22.10)?

- (A) TD3 uses twin critics and takes the minimum in the target.
- (B) SAC's actor uses `rsample` of a tanh-squashed Gaussian.
- (C) Both are on-policy.
- (D) Both use Polyak-averaged target networks.
- (E) SAC maximizes return plus an entropy term.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, D, E.**

- (A), (B), (D), (E) True.
- (C) Both are off-policy with replay buffers.

</details>

**Q98 (single).** In Worked example 22.2 the quantum control policy is *open-loop*. This means

- (A) the action at time $t$ depends only on $t$, not on the observed quantum state
- (B) the policy uses the full wave function
- (C) the reward is given at every step
- (D) the simulator is a black box with no `matrix_exp`

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A.** A `(T, 3)` table of logits, one categorical per time step.

- (B) That is closed-loop control (Project 22.2).
- (C) The reward is the final fidelity only.
- (D) The simulator uses precomputed `matrix_exp` propagators.

</details>

**Q99 (multiple — select all that apply).** In Worked example 22.2, which statements are correct?

- (A) Random pulses reach a mean fidelity of about 0.5.
- (B) The final most likely pulse reached fidelity 0.9963.
- (C) The propagators are computed once with `torch.linalg.matrix_exp` on `complex128` tensors.
- (D) A batch of 64 pulse sequences is simulated in parallel with `einsum`.
- (E) The reward is differentiated through the simulator.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: A, B, C, D.**

- (A) `0.502`.
- (B), (C), (D) True.
- (E) False: REINFORCE uses only `log_prob` of the sampled actions; differentiating through the simulator would be the GRAPE approach.

</details>

**Q100 (single).** Your new PPO implementation fails on CartPole. Which first step does the chapter recommend?

- (A) Switch to a bigger network.
- (B) Run trivial known-answer tests (one-step bandit, two-step chain, state-dependent bandit) and check shapes, detached targets, entropy, KL and explained variance.
- (C) Increase the number of seeds to 100 and average.
- (D) Switch to DQN.

<details markdown="1"><summary>Answer and explanation</summary>

**Correct: B.** The checklist of section 22.9.4: isolate the bug on environments where the answer is known.

- (A) Capacity is rarely the issue on CartPole.
- (C) Averaging a broken algorithm does not fix it.
- (D) Changing the algorithm hides the bug instead of finding it.

</details>

## Score guide

| Score | Interpretation |
|---|---|
| 90–100 | Mastery: you can implement and debug RL algorithms from scratch. |
| 75–89 | Solid: revisit the sections where you missed questions, especially GAE and PPO details. |
| 60–74 | Developing: rework the exercises with full solutions before moving on. |
| below 60 | Reread [Chapter 22](../chapters/22-reinforcement-learning.md) and rerun every code block yourself. |
