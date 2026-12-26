"""Candidate task 1: multi-digit multiplication.

Difficulty knob: level 1 = 2-digit x 1-digit, level 2 = 2 x 2, level 3 = 3 x 2, level 4 = 3 x 3, ...
"""
import random
import re


def generate(level, n, seed=0):
    rng = random.Random(f"multiply-{level}-{seed}")
    digits_a, digits_b = 2 + (level - 1) // 2, 1 + level // 2
    problems = []
    for _ in range(n):
        a = rng.randint(10 ** (digits_a - 1), 10 ** digits_a - 1)
        b = rng.randint(max(2, 10 ** (digits_b - 1)), 10 ** digits_b - 1)  # never x 1
        problems.append({
            "question": f"What is {a} * {b}? Show your working, then write the final number inside <answer></answer> tags.",
            "answer": a * b,
        })
    return problems


def extract_answer(completion):
    """The text inside the last <answer>...</answer>, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    return found[-1].strip() if found else None


def reward(problem, completion):
    answer = extract_answer(completion)
    if answer is None:
        return 0.0
    # Exactly one integer (thousands commas allowed), so listing several guesses scores 0.
    if not re.fullmatch(r"-?(\d+|\d{1,3}(,\d{3})+)", answer, re.ASCII):
        return 0.0
    return 1.0 if answer.replace(",", "") == str(problem["answer"]) else 0.0
