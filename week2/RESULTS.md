# Week 2 results: which task can Qwen2.5-0.5B-Instruct learn?

**Pick: multi-digit multiplication** ([`task_multiply.py`](task_multiply.py)).

Every row is 50 problems x 4 samples at temperature 1, with at most 300 new tokens.

| Task | Level | Base accuracy | Mixed groups | Average length (tokens) | Cut off |
| --- | --- | --- | --- | --- | --- |
| **Multiplication** | 1 (2-digit x 1-digit) | **37.5%** | **82%** | 71 | 1.5% |
| **Multiplication** | 2 (2-digit x 2-digit) | **16.0%** | **40%** | 74 | 1.0% |
| Calendar | 1 (same month) | 2.5% | 10% | 166 | 15.5% |
| Calendar | 2 (crosses a month end) | 0.0% | 0% | 190 | 22.5% |
| Countdown | 1 (2 numbers) | 0.0% | 0% | 206 | 40.0% |
| Countdown | 2 (3 numbers) | 0.0% | 0% | 225 | 45.0% |

## Why multiplication

It is the only candidate inside the 5-60% range at level 1, and most of its groups are mixed, so GRPO gets a signal from the first step. On Countdown and at calendar level 2, every sample scored 0. Every advantage would then be 0, and the model would have nothing to learn from. Multiplication also has a clean difficulty knob (more digits), an exact checker and short completions, which keeps training cheap.

The catch is that much of the level 1 score is about **format**, not arithmetic. I counted the samples whose final number was right even though the reward was 0:

| Multiplication, 200 samples each | Level 1 | Level 2 |
| --- | --- | --- |
| Correct number, correct format (reward 1) | 75 | 32 |
| Correct number, missing or messy `<answer>` tags (reward 0) | 81 | 42 |
| Everything else (mostly wrong arithmetic) | 44 | 126 |
| **Right number, ignoring format** | **78%** | **37%** |

(With no tags, "right number" means the last number in the text was the answer, so this is an estimate.)

So level 1 is mostly a formatting exercise, while level 2 is a real arithmetic problem. The plan is to use level 1 as a warm-up that teaches the tags, then train on level 2. I would report accuracy both with and without the format requirement, so that learning to write tags isn't mistaken for learning to multiply. Level 1 has only 720 different problems, so the held-out test set has to be kept apart explicitly.

## What the failures looked like

- **Multiplication:** usually a correct line such as `98 * 2 = 196` followed by "the final answer is 196" with no tags, or the whole equation inside the tags. Real mistakes come from bad decompositions, such as "97 is 7 more than 90", then `7 x 7 = 49`, then losing track of the sum.
- **Calendar:** wrong day counting, impossible dates ("January 36, 2012"), and answers written as "October 15, 2016" instead of YYYY-MM-DD. 71% of level 1 samples had no complete tags, but only 9 of those 142 ended on the right date, so format is not the main problem.
- **Countdown:** rambling until the length limit, inventing extra numbers, reusing numbers, or claiming false equalities such as `3 * (18 - 3) = 54`. At level 1 a correct expression appeared somewhere in the text in 29 of 200 samples, but never as the tagged answer, so the model doesn't recognise it when it finds it.

## Notes

- `completion_logprobs` matches `generate()` to within 0.00015 (float32, CPU).
- LoRA (r = 16, attention projections) trains 2,162,688 of 496,195,456 parameters, or 0.44%.
- The first wording of the questions said "give only the final answer". In a small pilot that made the model skip its reasoning, so I changed it to "show your working" for all three tasks before the runs above, and kept it fixed after that.
- The scorecards ran `scorecard.py`'s own code with 4 problems per batch, in fp16 on an Apple M2 GPU. Sampling is random, so a rerun on other hardware will give slightly different numbers.
- Each `scorecard_*.json` holds the summary and the first 40 samples.
