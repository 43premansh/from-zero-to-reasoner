"""
Plot vanilla REINFORCE vs REINFORCE + baseline, 3 seeds each, in one figure.

First run (from week1/):
    for s in 0 1 2; do
        python reinforce_cartpole.py --seed $s --save
        python reinforce_cartpole.py --seed $s --save --baseline
    done
Then:
    python plot_curves.py
"""
import numpy as np
import matplotlib.pyplot as plt

SEEDS = [0, 1, 2]
WINDOW = 20          # smoothing window (episodes)
SOLVED = 475         # CartPole-v1 counts as solved at a 475+ average
COLORS = {"vanilla": "#d95f02", "baseline": "#1b6ac9"}
LABELS = {"vanilla": "vanilla (normalised returns)", "baseline": "baseline: G - V(s)"}
STYLES = ["-", "--", ":"]


def smooth(x, w=WINDOW):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def first_solved(lengths):
    """First episode at which the 20-episode mean reaches SOLVED, or None."""
    s = smooth(lengths)
    hits = np.nonzero(s >= SOLVED)[0]
    return int(hits[0]) + WINDOW if len(hits) else None


fig, ax = plt.subplots(figsize=(9, 5))
print(f"{'run':<16}{'solved at ep':>14}{'mean last 100':>16}{'std last 100':>14}")
summary = {}
for method in ["vanilla", "baseline"]:
    last100 = []
    for seed, style in zip(SEEDS, STYLES):
        lengths = np.load(f"results/{method}_seed{seed}.npy")
        s = smooth(lengths)
        ax.plot(range(WINDOW - 1, len(lengths)), s, color=COLORS[method], linestyle=style,
                linewidth=1.8, label=f"{LABELS[method]}, seed {seed}")
        solved = first_solved(lengths)
        tail = lengths[-100:]
        last100.append(tail.mean())
        print(f"{method + ' s' + str(seed):<16}{str(solved):>14}{tail.mean():>16.1f}{tail.std():>14.1f}")
    summary[method] = last100

print()
for method, vals in summary.items():
    print(f"{method:<10} mean of last-100 across seeds: {np.mean(vals):6.1f}   "
          f"spread between seeds (std): {np.std(vals):5.1f}")

ax.axhline(500, color="grey", linewidth=0.8, alpha=0.6)
ax.set_xlabel("episode")
ax.set_ylabel(f"steps balanced, {WINDOW}-episode mean (max 500)")
ax.set_title("REINFORCE on CartPole-v1: vanilla vs. learned baseline V(s), seeds 0-2")
ax.set_ylim(0, 520)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("baseline_vs_vanilla.png", dpi=130, bbox_inches="tight")
print("\nsaved baseline_vs_vanilla.png")
