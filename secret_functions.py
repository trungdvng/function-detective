"""
secret_functions.py

These are the six "secret" functions the LLM agent must deduce.
This file is the answer key — agent.py must NEVER import or read this file's source.
It should only call these functions through the black-box wrapper in agent.py and observe input -> output pairs.
"""

import math


# ---------- Single-variable functions ----------

def func_1(x):
    """Easy: linear function."""
    return 4 * x - 9


def func_2(x):
    """Medium: cubic function."""
    return x**3 - 2 * x


def func_3(x):
    """
    Hard: log-based function with rounding.
    Only defined for x > -10 (so that x + 10 > 0, log is valid).
    """
    return round(x * math.log(x + 10, 2))


# ---------- Two-variable functions ----------

def func_4(x, y):
    """Easy: linear combination."""
    return 3 * x - y


def func_5(x, y):
    """Medium: expands to x^2 + xy + y^2."""
    return (x + y)**2 - x * y


def func_6(x, y):
    """
    Hard: greatest common divisor, with a fallback for non-integer inputs (GCD is undefined there).
    """
    if x == int(x) and y == int(y):
        return math.gcd(int(x), int(y))
    else:
        return -1