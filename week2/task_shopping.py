"""Candidate task 4: shopping word problems. Add up the bill, take off any discount, give the change.

Difficulty knob: level 1 = two items with small numbers, level 2 = two items with 2-digit quantities
and prices, level 3 = level 2 plus a percentage discount on the whole bill.
"""
import random
import re

ITEMS = ["pens", "notebooks", "stickers", "pencils", "bottles", "erasers", "folders", "markers"]


def generate(level, n, seed=0):
    rng = random.Random(f"shopping-{level}-{seed}")
    problems = []
    while len(problems) < n:
        first, second = rng.sample(ITEMS, 2)
        if level == 1:
            (a, b), (p, q) = [rng.randint(2, 9) for _ in range(2)], [rng.randint(3, 20) for _ in range(2)]
        else:
            (a, b), (p, q) = [rng.randint(11, 30) for _ in range(2)], [rng.randint(11, 60) for _ in range(2)]
        bill = a * p + b * q
        discount = rng.choice([10, 20, 25]) if level >= 3 else 0
        if bill * (100 - discount) % 100:
            continue  # keep every answer a whole number
        bill = bill * (100 - discount) // 100
        step = 100 if level == 1 else 500
        paid = (bill // step + 1) * step  # the next round amount above the bill
        offer = f"The shop takes {discount}% off the total bill. " if discount else ""
        problems.append({
            "question": (f"Asha buys {a} {first} at {p} rupees each and {b} {second} at {q} rupees each. "
                         f"{offer}She pays with {paid} rupees. How many rupees of change does she get? "
                         "Show your working, then write the final number inside <answer></answer> tags."),
            "answer": paid - bill,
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
