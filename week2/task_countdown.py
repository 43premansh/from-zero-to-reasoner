"""Candidate task 2: Countdown. Combine the given numbers with + - * / to hit a target.

Difficulty knob: level + 1 numbers, so level 1 = 2 numbers, level 2 = 3, level 3 = 4.
The target is built from a random expression over the numbers, so every problem is solvable.
"""
import ast
import random
import re
from fractions import Fraction


def _apply(op, a, b):
    if op is ast.Add:
        return a + b
    if op is ast.Sub:
        return a - b
    if op is ast.Mult:
        return a * b
    if op is ast.Div:
        return a / b  # Fraction, so there is no rounding error
    raise ValueError("operator not allowed")


def generate(level, n, seed=0):
    rng = random.Random(f"countdown-{level}-{seed}")
    problems = []
    while len(problems) < n:
        numbers = [rng.randint(2, 20) for _ in range(level + 1)]
        pool = [(Fraction(x), str(x)) for x in numbers]
        try:
            while len(pool) > 1:
                a, b = (pool.pop(rng.randrange(len(pool))) for _ in range(2))
                sym, op = rng.choice([("+", ast.Add), ("-", ast.Sub), ("*", ast.Mult), ("/", ast.Div)])
                pool.append((_apply(op, a[0], b[0]), f"({a[1]} {sym} {b[1]})"))
        except ZeroDivisionError:
            continue
        target, solution = pool[0]
        if target.denominator != 1 or not 1 <= target <= 200 or target in numbers:
            continue
        shown = ", ".join(map(str, numbers))
        problems.append({
            "question": (f"Using the numbers {shown}, write an arithmetic expression that equals {target}. "
                         "Use every number exactly once, with only +, -, *, / and parentheses. "
                         "Show your working, then write the final expression inside <answer></answer> tags."),
            "answer": solution[1:-1],  # one valid solution; any other valid one also scores
            "numbers": numbers,
            "target": int(target),
        })
    return problems


def extract_answer(completion):
    """The text inside the last <answer>...</answer>, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    return found[-1].strip() if found else None


def evaluate(expression):
    """(value, numbers used). Walks the syntax tree and never calls eval() on model output."""
    used = []

    def walk(node):
        if isinstance(node, ast.BinOp):
            return _apply(type(node.op), walk(node.left), walk(node.right))
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        raise ValueError("only integers and + - * / are allowed")

    return walk(ast.parse(expression, mode="eval").body), used


def reward(problem, completion):
    answer = extract_answer(completion)
    if answer is None or len(answer) > 200:
        return 0.0
    answer = answer.replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    # "8 * 3 = 24" is fine, but only if the claimed result really is the target.
    expression, equals, claimed = answer.partition("=")
    if equals and claimed.strip() != str(problem["target"]):
        return 0.0
    try:
        value, used = evaluate(expression.strip())
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, MemoryError):
        return 0.0
    return 1.0 if value == problem["target"] and sorted(used) == sorted(problem["numbers"]) else 0.0
