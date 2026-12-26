"""Candidate task 3: calendar reasoning. What date is N days after a given date?

Difficulty knob: level 1 stays inside one month, level 2 crosses exactly one month end,
level 3 and up jump (level - 2) * 60 to (level - 2) * 120 days, crossing several.
"""
import datetime as dt
import random
import re


def generate(level, n, seed=0):
    rng = random.Random(f"calendar-{level}-{seed}")
    first = dt.date(2000, 1, 1)
    problems = []
    while len(problems) < n:
        start = first + dt.timedelta(days=rng.randrange(365 * 30))
        if level <= 2:
            days = rng.randint(2, 28)
        else:
            days = rng.randint((level - 2) * 60, (level - 2) * 120)
        end = start + dt.timedelta(days=days)
        months = (end.year - start.year) * 12 + end.month - start.month
        if level <= 2 and months != level - 1:
            continue
        problems.append({
            "question": (f"What is the date {days} days after {start.isoformat()}? "
                         "Dates are written YYYY-MM-DD. Show your working, then write the final date "
                         "in that format inside <answer></answer> tags."),
            "answer": end.isoformat(),
        })
    return problems


def extract_answer(completion):
    """The text inside the last <answer>...</answer>, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    return found[-1].strip() if found else None


def reward(problem, completion):
    return 1.0 if extract_answer(completion) == problem["answer"] else 0.0
