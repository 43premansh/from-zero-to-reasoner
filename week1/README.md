# Week 1: RL foundations

Goal: get why the policy gradient works, then train your first agent with it.
About 8-10 hours. Due **Sunday 20 Dec, end of day**. Tag: `week1`.

## Read

You may go through these in order:

1. [OpenAI Spinning Up, Parts 1-3](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) (~2 h): what RL is, key concepts, the simplest policy gradient
2. [Lilian Weng, Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) (~1 h): up to REINFORCE and actor-critic is enough
3. [Sutton & Barto, chapter 13](http://incompleteideas.net/book/the-book-2nd.html) (~1.5 h): sections 13.1-13.4
4. [David Silver, lecture 7](https://www.davidsilver.uk/teaching/): if you'd rather watch than read
5. New to PyTorch? The [60-minute blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) helps

By the end you may be able to explain returns and discounting, the log-derivative trick, why REINFORCE is noisy, and why subtracting a baseline lowers the noise without adding bias.

## Set up

Fork the repo, then clone your fork (on your laptop or in Colab):

```
git clone https://github.com/<your-username>/from-zero-to-reasoner
cd from-zero-to-reasoner/week1
pip install torch gymnasium matplotlib
```

In Colab, put `!` before `git` and `pip`, and use `%cd` instead of `cd`. CartPole comes with `gymnasium`, and this week runs fine on a CPU.

## Run

```
python reinforce_cartpole.py                # vanilla REINFORCE
python reinforce_cartpole.py --seed 1       # another seed
python reinforce_cartpole.py --baseline     # works once you finish the TODOs
```

You may also play with `--episodes`, `--gamma` and `--lr`.

It takes under a minute and saves `cartpole_curve.png`. With seed 0 it looked like this, though your numbers will differ a bit. The climb is what matters:

```
episode   50  mean length (last 50):   27.4
episode  100  mean length (last 50):   89.4
...
episode  400  mean length (last 50):  500.0
episode  500  mean length (last 50):  500.0
```

500 is the max: the pole stayed up the whole episode.

## Your tasks

The `TODO`s in the script walk you through it:

1. Make `run_episode` also return the states it visited.
2. Add a small value network V(s) with its own optimiser.
3. Use `returns - V(s)` as the advantage, and train V(s) on the returns with an MSE loss.
4. Run with and without the baseline on 3 seeds each (0, 1, 2) and plot all six curves in one figure. Each run overwrites `cartpole_curve.png`, so you may save each run's episode lengths (e.g. `np.save`) and plot them together.

## Submit

You may push these to your fork and add the tag `week1`:

- `week1/reinforce_cartpole.py`: with the TODOs done, so `--baseline` runs
- `week1/baseline_vs_vanilla.png`: the six curves
- `week1/NOTE.md`: half a page. Did the baseline help, either in speed or in how much the seeds disagree? Why should it, mathematically?

How to tag is in the [main README](../README.md#submitting).

## Think about

- Why do we multiply log π(a|s) by the return, and not π(a|s) itself?
- What happens if you remove the return normalisation in the starter code?
- In week 3, GRPO uses the average reward of a group of samples as its baseline. How is that related to what you build this week?
