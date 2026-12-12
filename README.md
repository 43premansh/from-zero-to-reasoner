# From Zero to Reasoner

Teach a small language model to reason using reinforcement learning, on free Colab or Kaggle GPUs.

WiDS 6.0 · Analytics Club, IIT Bombay · 6 weeks · about 8-10 hours a week · Mentor: Shreyansh Tripathi ([@Shrey-tri-coder](https://github.com/Shrey-tri-coder))

## What's this about

In early 2025, DeepSeek-R1 showed that a model can learn to plan, check its own work and backtrack, just by being rewarded for correct final answers. People then reproduced this on models small enough for one GPU.

Here you may do the same thing yourself. You start from policy gradients, write GRPO from scratch, and use it to train Qwen2.5-0.5B-Instruct on a reasoning task you pick. The question you're answering along the way: can a model under 1B parameters learn a task it initially fails, using only an automatic checker as feedback?

## How it works

1. **Fork this repo** and work in your fork. Keep it public so your work can be checked.
2. A new `weekN/` folder shows up each week with things to read, something to run, and a few tasks. You may press **Sync fork** to pull it in.
3. When you're done, you may push to your fork and add that week's tag (see [Submitting](#submitting)).
4. Deadlines are every **Sunday, end of day**. Week 1 is due **20 Dec**.

| Week | You may work on | Tag |
| --- | --- | --- |
| 1 | REINFORCE on CartPole, with and without a baseline | `week1` |
| 2 | Language models as policies; pick your task | `week2` |
| 3 | GRPO from scratch on a toy task (midterm) | `midterm` |
| 4 | Your own task and reward; first training run | `week4` |
| 5 | Make it work, ablations, hunt for reward hacks | `week5` |
| 6 | Evaluate, push your model to Hugging Face, write the report (endterm) | `endterm` |

No presentations or videos. It's code, results and a short report.

## Submitting

Each week's folder says what to include. To submit, push to your fork and add the tag:

```
git tag week1
git push origin week1
```

No terminal? On your fork go to **Releases → Draft a new release**, type the tag, and publish.

Pushed more after tagging? You may move the tag: `git tag -f week1 && git push -f origin week1`.

A day or two late is fine. Please keep tokens and model weights out of git (model weights go to Hugging Face).

## Free GPUs

Weeks 1-3 run fine on a CPU or free Colab. From week 4 you'll want a GPU:

- **Kaggle** gives roughly 30 free GPU hours a week once you verify your phone number. Good for long runs.
- **Colab** gives a free T4 with a daily limit that varies. Good for short tests.
- The T4 has no bf16, so use fp16. Try every change on a tiny run (a few steps) before a long one, save checkpoints to Drive or Kaggle output, and stop idle sessions so you don't burn hours.

## Picking a task

Any task works if it has a problem generator, an automatic checker, a difficulty knob, and the base model solves roughly 5-60% of the easiest level. (If every sample in a group gets the same reward, there's nothing to learn from.)

Some ideas: Countdown, Sudoku, multi-digit multiplication, text-to-SQL, regex from examples, chess mate-in-1, knights-and-knaves puzzles, calendar reasoning, unit-conversion word problems. Or bring your own.

Whatever you pick, you may use this shape so results are easy to compare:

```python
def generate(level: int, n: int) -> list[dict]:       # problems with answers
    ...
def reward(problem: dict, completion: str) -> float:  # score in [0, 1]
    ...
```

## What you end up with

By the endterm, your fork may have a `final/` folder with:

- `task.py` and `tests/`: your generator and checker (at least 3 difficulty levels), plus tests that catch reward hacks
- `grpo_scratch/`: your own GRPO, plus one variant (Dr. GRPO, DAPO clip-higher, or a curriculum)
- `train.py`, `configs/`: the main training run (TRL or Unsloth + LoRA)
- `eval.py`, `results/`: scores for base vs. trained, including harder levels
- `ABLATIONS.md`: what you changed, one thing at a time, and what happened
- `README.md`, `requirements.txt`: how to reproduce your numbers, and a link to your model
- `report.pdf`: 4 pages with a reward curve, one reasoning trace where the model fixes its own mistake, the scorecard, and one reward hack you found and how you fixed it

Your trained model goes on Hugging Face as a public repo. We're collecting them here: https://huggingface.co/collections/shrey-blud/wids-60-from-zero-to-reasoner

After the endterm, a `LEADERBOARD.md` gets added here with everyone's results. Week 6 explains the small results file it reads.

## Grading, in short

Weeks 1 to 5 count for 30% (5 + 5 + 10 + 5 + 5), the final code for 45% and the report for 25%. You complete the project with 60% or more, a working GRPO loop of your own, and a model that beats its base on held-out problems. If your task honestly doesn't improve, that's still a finding: write down at least two fixes you tried, finish the rest of `final/`, and you can still complete.

AI tools are welcome. Just make sure you understand your own GRPO code line by line.

## Reading list

- [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html): policy gradients
- [DeepSeekMath](https://huggingface.co/papers/2402.03300): where GRPO comes from
- [DeepSeek-R1](https://huggingface.co/papers/2501.12948): the R1-Zero result
- [TinyZero](https://github.com/Jiayi-Pan/TinyZero): a small R1-Zero replication on Countdown
- [TRL GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- [Dr. GRPO](https://arxiv.org/abs/2503.20783) and [DAPO](https://arxiv.org/abs/2503.14476): what goes wrong in R1-Zero-style training, and fixes

Each week's material lands in its own `weekN/` folder, starting with [`week1/`](week1/).
