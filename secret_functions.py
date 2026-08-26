"""
secret_functions.py

The six secret functions the LLM agent must deduce.
agent.py only calls these functions and observes input -> output pairs.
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
    Hard: logarithm base 2.
    Only defined for x > 0, the agent must discover both the domain limit and the form.
    """
    return math.log(x, 2)


# ---------- Two-variable functions ----------
def func_4(x, y):
    """Easy: linear combination."""
    return 3 * x - y


def func_5(x, y):
    """Medium: expands to x^2 + xy + y^2."""
    return (x + y)**2 - x * y


def func_6(x, y):
    """
    Hard: greatest common divisor, with a fallback for non-integer inputs.
    """
    if x == int(x) and y == int(y):
        return math.gcd(int(x), int(y))
    return -1