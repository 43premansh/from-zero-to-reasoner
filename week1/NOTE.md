# Week 1 note: does a baseline help REINFORCE?

![six curves](baseline_vs_vanilla.png)

| | first episode with 20-ep mean ≥ 475 | mean length, last 100 episodes |
| --- | --- | --- |
| vanilla, seeds 0 / 1 / 2 | 267 / 217 / 384 | 92 / 216 / 150 |
| baseline, seeds 0 / 1 / 2 | 222 / 108 / 117 | 486 / 496 / 384 |

(500 episodes per run, γ = 0.99, lr = 1e-2 for both the policy and V(s). `python plot_curves.py` reproduces the table.)

**Speed: yes.** With V(s) as the baseline, all three seeds first reach the 475 "solved" level between episodes 108 and 222. Vanilla takes 217 to 384.

**Stability: yes.** Once vanilla solves the task, it doesn't stay there. All three vanilla seeds reach about 500, then collapse (seed 0 falls from 470 to about 65). The baseline runs mostly stay near 500 and recover when they dip. Over the last 100 episodes, the average across seeds is 455 with the baseline and 153 without.

**Do the seeds agree more? Only partly.** Early on, the baseline curves bunch together much more tightly. But the spread of the final scores between seeds is about the same for both (std ≈ 51 vs 51), because baseline seed 2 had a dip near episode 420. Three seeds is too few to say more.

One caveat: vanilla divides its returns by their std, but the baseline version uses the raw `G - V(s)`. So the two methods also differ in step size, not only in the baseline.

## Why it should help (the maths)

The policy gradient is ∇J = E[ Σₜ ∇log π(aₜ|sₜ) · Gₜ ]. Subtracting any b(sₜ) that doesn't depend on the action adds no bias, because its expected contribution is zero:

E_{a∼π}[ ∇log π(a|s) · b(s) ] = b(s) · Σₐ π(a|s) ∇log π(a|s) = b(s) · ∇ Σₐ π(a|s) = b(s) · ∇1 = 0.

So the average gradient is unchanged, but its variance can drop a lot. In CartPole every reward is +1, so every Gₜ is positive. Without a baseline, every action taken gets pushed up, and only the *size* of the push tells good from bad, so the signal is mostly noise. With b(s) = V(s), the expected return from sₜ, the weight Gₜ − V(sₜ) is an *advantage*. It is positive only when the action did better than usual from that state, and negative otherwise. A near-optimal choice of b lowers the variance the most, which means smaller, better-aimed updates. That fits what the runs show: faster learning, and fewer catastrophic collapses after solving the task.

The starter's normalisation, (G − mean)/std, is a crude version of the same idea. Its baseline is one number per episode, not one per state.

**Link to GRPO (week 3):** GRPO drops the learned V(s). It samples a group of answers to the same prompt and uses the group's mean reward (divided by the group's std) as the baseline. That is the same unbiased-baseline argument, with a Monte-Carlo estimate of V(prompt) in place of a value network.
