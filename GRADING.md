# Grading

Everything is graded from what is in your fork at each tag. There are no presentations or videos.

## How submissions are collected

- The mentor runs [`tools/check_submissions.py`](tools/check_submissions.py) on every fork at each tag. It checks the required files and scans for leaked tokens and model weights. You can run it on your own fork before the deadline.

- At each deadline you push your work and add the tag: `week1`, `week2`, `midterm`, `week4`, `week5`, `endterm`.
- The mentor collects every fork at its tag within 1–2 days after the deadline. Anything pushed after collection is not graded.
- Tags are matched case-insensitively. If a tag is missing, your latest `main` branch is taken instead, once only. After that, a missing tag means not submitted.

## Weights

| Component | Tag | Weight |
| --- | --- | --- |
| Week 1 task | `week1` | 5% |
| Checkpoint 1 | `week2` | 5% |
| Midterm | `midterm` | 10% |
| Checkpoint 2 | `week4` | 5% |
| Week 5 task | `week5` | 5% |
| Final code | `endterm` | 45% |
| Final report | `endterm` | 25% |

## Weekly checklists

Each item is checked in your fork at the tag. File names are fixed (see [What each submission must contain](README.md#what-each-submission-must-contain)).

**Week 1 (`week1`)**
- [ ] `week1/reinforce_cartpole.py` runs with `--baseline` (TODOs finished)
- [ ] `week1/baseline_vs_vanilla.png`: with vs. without baseline, 3 seeds each
- [ ] `week1/NOTE.md`: half-page explanation of why a baseline lowers variance

**Checkpoint 1 (`week2`)**
- [ ] Notebook or script in `week2/` computes per-token log-probs for Qwen2.5-0.5B-Instruct
- [ ] `week2/RESULTS.md`: base accuracy on 3 candidate tasks and your chosen task
- [ ] Chosen task has a generator, a checker, a difficulty knob, and 5–60% base accuracy at the easiest level
- The mentor approves each task during Week 3. If two mentees pick the same setup, the later one changes the task or its difficulty knob.

**Midterm (`midterm`)**
- [ ] Own GRPO loop in plain PyTorch in `week3/` (group sampling, group-normalised advantage, clipped ratio, KL to a reference)
- [ ] `week3/reward_curve.png`: reward rising on a toy task (model ≤0.5B, short outputs)
- [ ] `week3/NOTES.md` explains your loss code line by line

**Checkpoint 2 (`week4`)**
- [ ] `final/task.py` implements `generate(level, n)` and `reward(problem, completion)`
- [ ] `final/week4_reward_curve.png`: first full training run on your own task with TRL or Unsloth + LoRA

**Week 5 (`week5`)**
- [ ] `final/train.py --config final/configs/<name>.yaml` runs with a fixed seed
- [ ] `final/tests/test_reward.py` passes
- [ ] Your GRPO variant implemented in `final/grpo_scratch/`
- [ ] `final/ABLATIONS.md`: ablation table (one change at a time) and one reward hack with its fix

## Final code (45%)

The mentor clones your `endterm` tag and checks:

| Check | How |
| --- | --- |
| Tests pass | `pytest final/tests` |
| Results reproduce | `python final/eval.py --n 50` on your Hugging Face model; the score must be close to the one in `final/results/` |
| Trained model beats base | `final/results/` plus the re-run above |
| Generator has ≥3 levels; checker rejects hacks | Reading `final/task.py` and the tests (≥10 cases) |
| GRPO variant implemented and compared | Reading `final/grpo_scratch/` and `final/ABLATIONS.md` |
| Reproducible | `final/README.md` has exact commands and the model link; `final/requirements.txt` exists |
| Public and clean | Model is public on Hugging Face; no tokens or weights in the repo |

## Final report (25%)

`final/report.pdf`, 4 pages, containing:

1. A reward/accuracy curve that starts near zero and climbs
2. An annotated reasoning trace where the model catches its own mistake
3. A held-out scorecard: base 0.5B vs. trained 0.5B vs. base 1.5B/3B, including harder levels
4. One reward hack from your run, and the fix
5. Ablations and honest limitations

## Completing the project

You complete the project with **at least 60% overall** plus the minimum result:

- your GRPO-from-scratch loop works, **and**
- your trained model beats its base model on held-out problems.

If your task genuinely does not improve, you still complete if you document at least two fixes you tried (for example a lower difficulty level or a short SFT warm-up) **and** meet every final-code requirement.

## Leaderboard

Built only after all final submissions are collected, from verified `results/`. Sorted by gain over base, with whether the model beats the larger base model and its transfer to harder levels. It does not affect grades.
