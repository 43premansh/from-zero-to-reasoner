# From Zero to Reasoner

**Teaching small language models to think with reinforcement learning**
WiDS 6.0 · Analytics Club, IIT Bombay · Guided project · 6 weeks · 8–10 h/week
Mentor: Shreyansh Tripathi ([@Shrey-tri-coder](https://github.com/Shrey-tri-coder))

> **At a glance**
> - **Each week:** study the resources in that week's folder, do its task, push to your fork, add the tag.
> - **Submit:** fork this repo → work in your fork → push → tag `week1` · `week2` · `midterm` · `week4` · `week5` · `endterm`. Collected 1–2 days after each deadline. [How to tag](#submitting)
> - **Grading:** weekly items 30% (5 + 5 + 10 + 5 + 5) · final code 45% · final report 25%. Complete with ≥60% + a model that beats its base. [Details](GRADING.md)
> - **Final deliverable:** a reproducible `final/` folder (task, tests, your own GRPO + variant, train, eval, results), your model on Hugging Face, and a 4-page `report.pdf`. No presentations or videos.

In early 2025, DeepSeek-R1 showed that a language model can learn to reason (plan, check its own work, backtrack) through reinforcement learning alone, rewarded only for reaching the right final answer. Open replications such as TinyZero reproduced this "aha moment" on models small enough to train on a single GPU.

In this project you implement that recipe yourself. You go from policy gradients to GRPO, written from scratch, and use it to train a sub-1B open model (Qwen2.5-0.5B-Instruct) on a task of your choice, on free Colab or Kaggle GPUs.

## The question each mentee answers

> Can a language model under 1B parameters learn to solve a reasoning task it initially fails, using only RL against an automatic checker and free-tier compute? Does what it learns transfer to harder problems it never saw?

Your final report presents four exhibits:

1. A reward/accuracy curve that starts near zero and climbs
2. One annotated reasoning trace where the model catches and fixes its own mistake
3. A held-out scorecard: base 0.5B vs. trained 0.5B vs. a larger base model (1.5B/3B)
4. One reward hack found in your own run, and the fix

Together, the cohort finds out which kinds of reasoning a 0.5B model can learn from RL alone, and which it cannot.

## Plan

| Week | Theme | Build | Deliverable | Tag | Weight |
| --- | --- | --- | --- | --- | --- |
| 1 | RL foundations | REINFORCE on CartPole (PyTorch + Gymnasium) | Learning curves + note on baselines | `week1` | 5% |
| 2 | LMs as policies | Per-token log-probs and base accuracy for Qwen2.5-0.5B on 3 candidate tasks | **Checkpoint 1:** baseline scorecard + chosen task | `week2` | 5% |
| 3 | GRPO from scratch | ~200-line GRPO loop in plain PyTorch on a toy task (model ≤0.5B, short outputs) | **Midterm:** rising reward curve + `NOTES.md` explaining your loss | `midterm` | 10% |
| 4 | Your task, your reward | `final/task.py` (generator + checker); first run with TRL GRPOTrainer / Unsloth + LoRA | **Checkpoint 2:** first run on your own task | `week4` | 5% |
| 5 | Make it work, then break it | `final/train.py`, checker tests, your GRPO variant, ablations, hunt for reward hacks | Ablation table + one hack and its fix | `week5` | 5% |
| 6 | Breakthrough | Held-out and harder-level evaluation; push your model to Hugging Face | **Endterm:** complete `final/` folder + `report.pdf` | `endterm` | 70% |

There are no presentations or videos. Everything is graded from what you submit: code, results and a report.

Materials are released week by week: [Week 1 is here](week1/).

### Every week folder has the same sections

1. **Study:** readings and videos, in order, with time estimates
2. **Setup:** what to download or install, and from where
3. **Run:** the exact commands, in Colab, Kaggle or locally
4. **Expected output:** what you should see if it works
5. **Your tasks:** what to change or build
6. **Submit:** the exact files to push and the tag to add
7. **Checkpoint questions:** discussed at the weekly sync

### What each submission must contain

The file names are fixed so submissions can be checked automatically.

| Tag | Required files in your fork |
| --- | --- |
| `week1` | `week1/reinforce_cartpole.py` (baseline finished), `week1/NOTE.md`, `week1/baseline_vs_vanilla.png` |
| `week2` | `week2/RESULTS.md` (base accuracy on 3 tasks + your chosen task), your notebook or script in `week2/` |
| `midterm` | `week3/` GRPO code (`.py` or `.ipynb`), `week3/reward_curve.png`, `week3/NOTES.md` |
| `week4` | `final/task.py`, `final/week4_reward_curve.png` |
| `week5` | `final/train.py`, `final/configs/*.yaml`, `final/tests/test_reward.py`, `final/grpo_scratch/`, `final/ABLATIONS.md` |
| `endterm` | everything in `week5`, plus `final/eval.py`, `final/results/`, `final/README.md` (with your Hugging Face model link), `final/requirements.txt`, `final/report.pdf` |

## Task menu

Any task works if it has a problem generator, an automatic checker, a difficulty knob, and a base-model success rate of roughly 5–60% at the easiest level. (If every sample in a GRPO group gets the same reward, the advantage is zero and nothing is learned.)

Countdown arithmetic · Sudoku · multi-digit multiplication · Text-to-SQL on SQLite · regex from examples · chess mate-in-1/2 · knights-and-knaves logic · calendar reasoning · unit-conversion word problems · bring your own (approved at Checkpoint 1)

Every task implements the same interface so results are comparable on the cohort leaderboard:

```python
def generate(level: int, n: int) -> list[dict]:   # problems with answers
    ...
def reward(problem: dict, completion: str) -> float:  # score in [0, 1]
    ...
```

## How the project runs

### Setup (Week 1)

1. Create free accounts: Google (Colab), Kaggle (verify your phone number to get GPU access), GitHub and [Hugging Face](https://huggingface.co).
2. **Fork this repo** and do all your work in your fork. Your fork stays public.
3. Fill in the registration form **once** (link in the WhatsApp group): name, roll number, GitHub username, fork link.

No local GPU is needed. Use Colab for short runs and Kaggle for long ones.

Libraries: Python 3.10+, `torch`, `gymnasium` (Weeks 1–3); `transformers`, `trl` or `unsloth`, `peft` (Weeks 4–6).

### Where your work goes

```
README.md, GRADING.md, tools/  <- the mentor's files: do not edit
week1/ ... week5/               <- starter files + your weekly work
final/                          <- create this yourself: all endterm work
  task.py  tests/  grpo_scratch/  train.py  configs/
  eval.py  results/  ABLATIONS.md  README.md  requirements.txt  report.pdf
```

- New material arrives as new week folders. Press **Sync fork** on GitHub to pull it in. Released folders are never edited, so syncing will not conflict with your work.
- **Never commit tokens or API keys.** Keep your Hugging Face and W&B tokens in Colab or Kaggle Secrets.
- **Never push model weights to GitHub.** Weights go to Hugging Face only.

### Submitting

At each deadline, push your work and add that week's tag: `week1`, `week2`, `midterm`, `week4`, `week5`, `endterm`.

- With git: `git tag week1 && git push origin week1`
- In the browser: on your fork, go to **Releases → Draft a new release**, type the tag name, and click **Publish release**.

Check your submission yourself before the deadline: `python tools/check_submissions.py --tag week1 --fork <your fork URL>` lists anything missing. The mentor collects every fork at its tag within 1–2 days after the deadline. Anything pushed after collection is not graded. If you forget a tag, your latest `main` branch is taken instead, once only.

### Final deliverable (`endterm`)

Code (45%), all in `final/`:

- `task.py`: `generate(level, n)` and `reward(problem, completion)`, with at least 3 difficulty levels
- `tests/test_reward.py`: at least 10 cases, including known hacks that must score 0
- `grpo_scratch/`: your own GRPO trainer plus **one variant you implement** (Dr. GRPO loss, DAPO clip-higher, or a curriculum), compared at small scale
- `train.py --config configs/main.yaml`: main training with TRL or Unsloth + LoRA (fp16), fixed seed, checkpoints saved to Drive
- `eval.py --n N`: reproduces your scorecard on held-out and harder levels
- `results/`: your evaluation outputs (every problem, completion, reward and score)
- `ABLATIONS.md`: your ablation table (one change at a time)
- `README.md`: exact commands to reproduce your numbers and your Hugging Face model link
- `requirements.txt`: the packages and versions you used

Report (25%): `final/report.pdf`, 4 pages, with the four exhibits above plus your ablations and honest limitations.

Your trained model goes on Hugging Face as a public repo, e.g. `<username>/<task>-reasoner-0.5b`. Qwen2.5-3B is used for evaluation only; do not fine-tune or republish it.

### Grading

| Component | Weight |
| --- | --- |
| Week 1 task | 5% |
| Checkpoint 1 (Week 2) | 5% |
| Midterm (Week 3) | 10% |
| Checkpoint 2 (Week 4) | 5% |
| Week 5 task | 5% |
| Final code | 45% |
| Final report | 25% |

To complete the project you need **at least 60% overall** and the minimum result: your GRPO-from-scratch loop works, and your trained model beats its base model on held-out problems. If your task genuinely does not improve, you still complete if you document at least two fixes you tried (for example a lower difficulty level or a short SFT warm-up) and meet every final-code requirement. A plateau is a real finding.

See [GRADING.md](GRADING.md) for exactly what is checked.

### Leaderboard

After all final submissions are in, the mentor builds a cohort leaderboard from your verified `results/`: gain over base, whether your model beats the larger base model, and transfer to harder levels. It is for our shared findings and does not affect grades. All models are collected here: https://huggingface.co/collections/shrey-blud/wids-60-from-zero-to-reasoner

### Using AI tools

You are welcome to use any LLM or agentic coding tool. Put a paper in its context and ask it for intuitive explanations and questions. But you must understand your own GRPO code line by line: that is what `NOTES.md` in Week 3 checks.

## Core reading

- [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html): policy gradients
- [DeepSeekMath](https://huggingface.co/papers/2402.03300): introduces GRPO
- [DeepSeek-R1](https://huggingface.co/papers/2501.12948): the R1-Zero result
- [TinyZero](https://github.com/Jiayi-Pan/TinyZero): minimal R1-Zero replication on Countdown
- [TRL GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) and [DAPO](https://arxiv.org/abs/2503.14476): what goes wrong and how to fix it
