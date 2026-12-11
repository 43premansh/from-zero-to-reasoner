# Week 1: Reinforcement learning foundations

**Goal:** understand why the policy gradient works, and train your first agent with it.
**Time:** 8–10 hours. **Tag:** `week1` · **Weight:** 5%

## 1. Study (in this order)

1. **OpenAI Spinning Up, Parts 1–3** (~2 h): what RL is, key concepts, and the simplest policy gradient.
   https://spinningup.openai.com/en/latest/spinningup/rl_intro.html
2. **Lilian Weng, "Policy Gradient Algorithms"** (~1 h): read up to and including REINFORCE and actor-critic.
   https://lilianweng.github.io/posts/2018-04-08-policy-gradient/
3. **Sutton & Barto, Chapter 13** (~1.5 h): free online; sections 13.1–13.4 are enough.
   http://incompleteideas.net/book/the-book-2nd.html
4. **David Silver's RL course, Lecture 7** (optional, if you prefer video).
   https://www.davidsilver.uk/teaching/
5. **New to PyTorch?** Do the 60-minute blitz first.
   https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html

By the end of the week you should be able to explain:

- MDPs, returns and discounting
- The policy gradient theorem and the log-derivative trick
- Why REINFORCE has high variance, and why subtracting a baseline keeps the gradient unbiased but lowers variance
- The advantage function A(s, a) = Q(s, a) − V(s)

## 2. Setup: what to download, and from where

1. **Fork this repo** (button at the top right of the [main repo](https://github.com/Shrey-tri-coder/from-zero-to-reasoner)), then get your fork:
   - **Locally:** `git clone https://github.com/<your-username>/from-zero-to-reasoner`
   - **In Colab:** in a cell, run `!git clone https://github.com/<your-username>/from-zero-to-reasoner` then `%cd from-zero-to-reasoner/week1`
2. **Install the packages** (from PyPI; Colab already has `torch` and `matplotlib`):
   ```
   pip install torch gymnasium matplotlib
   ```
   CartPole comes with `gymnasium`, so there is nothing else to download. This week runs on a CPU; no GPU is needed.

## 3. Run

From inside `week1/`:

```
python reinforce_cartpole.py                 # vanilla REINFORCE, seed 0
python reinforce_cartpole.py --seed 1        # another seed
python reinforce_cartpole.py --baseline      # works only after you finish the TODOs
```

Flags: `--episodes` (default 500), `--gamma` (0.99), `--lr` (0.01), `--seed` (0), `--baseline`.

## 4. Expected output

Vanilla REINFORCE prints the mean episode length every 50 episodes and saves `cartpole_curve.png` in the folder you ran it from. It takes under a minute on a laptop CPU. A run with seed 0 looked like this:

```
episode   50  mean length (last 50):   27.4
episode  100  mean length (last 50):   89.4
...
episode  400  mean length (last 50):  500.0
episode  500  mean length (last 50):  500.0
saved cartpole_curve.png
```

500 is the maximum (the pole stayed up for the whole episode). Your exact numbers will differ with the seed and your machine; what matters is the climb. `--baseline` raises `NotImplementedError` until you finish the TODOs.

## 5. Your tasks (marked `TODO` in the file)

1. Make `run_episode` also return the visited states.
2. Add a small value network V(s) with its own optimiser.
3. Use `returns − V(s_t)` as the advantage, and fit V(s) to the returns with an MSE loss.
4. Run both versions with 3 seeds each (0, 1, 2) and plot all six learning curves on one figure.

## 6. Submit

Push these files to your fork, then add the tag `week1` ([how to tag](../README.md#submitting)):

- `week1/reinforce_cartpole.py`: with the TODOs finished, so `--baseline` runs
- `week1/baseline_vs_vanilla.png`: the six-curve figure from task 4
- `week1/NOTE.md`: half a page. Did the baseline speed up learning or reduce the spread across seeds? Why should it, mathematically?

## 7. Checkpoint questions (discussed at the weekly sync)

- Why do we multiply log π(a|s) by the return, and not π(a|s) itself?
- What happens to learning if you remove the return normalisation in the starter code?
- In Week 3, GRPO uses the *mean reward of a group of samples* as its baseline. How is that related to what you built this week?
