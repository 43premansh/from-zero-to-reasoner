# Week 2 results: which task can Qwen2.5-0.5B-Instruct learn?

**Pick: shopping word problems** ([`task_shopping.py`](task_shopping.py)): add up a bill, take off any discount, give the change.

*Changed on 30 Dec. My first pick was multi-digit multiplication, but someone else in the group had already chosen it, so I tested more ideas and switched.*

Every row is 50 problems x 4 samples at temperature 1, with at most 300 new tokens.

| Task | Level | Base accuracy | Mixed groups | Average length (tokens) | Cut off |
| --- | --- | --- | --- | --- | --- |
| **Shopping** | 1 (two items, small numbers) | **27.0%** | **76%** | 201 | 5.0% |
| **Shopping** | 2 (two items, 2-digit numbers) | **13.5%** | **48%** | 216 | 20.0% |
| **Shopping** | 3 (level 2 plus a discount) | **6.0%** | **24%** | 264 | 50.0% |
| Multiplication | 1 (2-digit x 1-digit) | 37.5% | 82% | 71 | 1.5% |
| Multiplication | 2 (2-digit x 2-digit) | 16.0% | 40% | 74 | 1.0% |
| Calendar | 1 (same month) | 2.5% | 10% | 166 | 15.5% |
| Calendar | 2 (crosses a month end) | 0.0% | 0% | 190 | 22.5% |
| Countdown | 1 (2 numbers) | 0.0% | 0% | 206 | 40.0% |
| Countdown | 2 (3 numbers) | 0.0% | 0% | 225 | 45.0% |

## Why shopping

Level 1 is inside the 5-60% range and three quarters of its groups are mixed, so GRPO gets a signal from the first step. Each problem takes several steps (two products, a sum, sometimes a discount, then a subtraction), so there is real reasoning to improve. The answer is one whole number that a checker can verify exactly.

As with multiplication, part of the low score is about **format**, not arithmetic. I counted the samples whose final number was right even though the reward was 0:

| 200 samples each | Shopping 1 | Shopping 2 | Shopping 3 | Multiplication 1 | Multiplication 2 |
| --- | --- | --- | --- | --- | --- |
| Correct number, correct format (reward 1) | 54 | 27 | 12 | 75 | 32 |
| Correct number, missing or messy `<answer>` tags (reward 0) | 123 | 97 | 50 | 81 | 42 |
| Everything else | 23 | 76 | 138 | 44 | 126 |
| **Right number, ignoring format** | **88.5%** | **62%** | **31%** | **78%** | **37%** |

(With no tags, "right number" means the last number in the text was the answer, so this is an estimate.)

So level 1 is mostly a formatting exercise, and the real room to improve is at levels 2 and 3. The plan is to use level 1 as a warm-up that teaches the tags, then move to level 2 and add level 3. I would report accuracy both with and without the format requirement, so that learning to write tags isn't mistaken for learning to reason.

Level 3 has a problem to fix first: half of its samples hit the 300-token limit before finishing. Its 6% is therefore partly a length problem, and training on it needs a higher limit.

## What the failures looked like

- **Shopping:** mostly correct working that ends in `\boxed{63}` or "the change is 46 rupees" with no tags, or the whole calculation written inside the tags. Real mistakes are wrong products (`23 x 58` given as 1374 instead of 1334), subtracting the wrong way round to get negative change, stopping at the bill without working out the change, and using one item where the problem says two.
- **Multiplication:** usually a correct line such as `98 * 2 = 196` followed by "the final answer is 196" with no tags, or the whole equation inside the tags. Real mistakes come from bad decompositions, such as "97 is 7 more than 90", then `7 x 7 = 49`, then losing track of the sum.
- **Calendar:** wrong day counting, impossible dates ("January 36, 2012"), and answers written as "October 15, 2016" instead of YYYY-MM-DD. 71% of level 1 samples had no complete tags, but only 9 of those 142 ended on the right date, so format is not the main problem.
- **Countdown:** rambling until the length limit, inventing extra numbers, reusing numbers, or claiming false equalities such as `3 * (18 - 3) = 54`. At level 1 a correct expression appeared somewhere in the text in 29 of 200 samples, but never as the tagged answer, so the model doesn't recognise it when it finds it.

## Notes

- `completion_logprobs` matches `generate()` to within 0.00015 (float32, CPU).
- LoRA (r = 16, attention projections) trains 2,162,688 of 496,195,456 parameters, or 0.44%.
- The first wording of the questions said "give only the final answer". In a small pilot that made the model skip its reasoning, so I changed it to "show your working" before the runs above, and used the same wording for every task after that.
- The scorecards ran `scorecard.py`'s own code with 4 problems per batch, in fp16 on an Apple M2 GPU. Sampling is random, so a rerun on other hardware will give slightly different numbers.
- Before choosing shopping I ran small pilots (12 problems x 4 samples per level) on four other ideas: solving equations, order of operations, unit conversion, and knights and knaves. The last two scored low (12.5%, and 0-4%). The first two scored 21-42%, but ignoring format the model already got 73-92% right, which leaves less to learn.
- Each `scorecard_*.json` holds the summary and the first 40 samples.
