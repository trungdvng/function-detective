"""
agent.py

An LLM agent formulating six secret functions from inputs and outputs only.

Approach:   try a spread of inputs, ask the LLM for a formula, 
            test that formula on new inputs, and send back any that it gets wrong.
"""

import ast, math, os, random
from collections import namedtuple

from dotenv import load_dotenv
from openai import AzureOpenAI

import secret_functions

random.seed(42)
load_dotenv()

client = AzureOpenAI(
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]

MAX_TOKENS = 16384                    # A safety stop for one reply.
MAX_LLM_CALLS = 4                     # Guard on spend: 6 functions x 4 calls is the worst case.
SAMPLE_RANGES = [(1, 10), (11, 100)]  # one bracket per stage; a retry moves to the next
EXTREMES = [0.5, -0.5, 1000, -1000]   # extreme test inputs

# e.g., math.log2(x) and math.log(x, 2) are both correct but not bit-identical.
TOLERANCE = dict(rel_tol=1e-12, abs_tol=1e-9)

Probe = namedtuple("Probe", "inputs output defined")


def probe(func_name, inputs):
    """One black-box call. The error message is dropped, keep only the fact that it failed."""
    try:
        return Probe(inputs, getattr(secret_functions, func_name)(*inputs), True)
    except Exception:
        return Probe(inputs, None, False)


def _draw(pool, taken):
    """Picks a value from pool that this batch has not used yet."""
    value = random.choice([v for v in pool if v not in taken] or pool)
    taken.add(value)
    return value


def choose_batch(stage, num_args):
    """
    Test inputs for one stage. A stage is one round of questioning: stage 0 draws from 1..10,
    stage 1 from 11..100, so a retry always uses numbers the model has not seen.
    Stage 0 also adds 0, 1, -1 and the EXTREMES, plus pairs that vary one argument at a time. 
    Every random value covers a different category (even, odd, negative, decimal).
    """
    low, high = SAMPLE_RANGES[min(stage, len(SAMPLE_RANGES) - 1)]
    first = stage == 0
    taken = {0, 1, -1} if first else set()

    ints = list(range(low, high + 1))
    even = _draw([n for n in ints if n % 2 == 0], taken)
    odd = _draw([n for n in ints if n % 2], taken)
    neg = -_draw(ints, taken)
    decimals = [round(low + (high - low) * i / 50, 1) for i in range(1, 50)]
    dec, neg_dec = _draw(decimals, taken), -_draw(decimals, taken)

    if num_args == 1:
        values = ([0, 1, -1] + EXTREMES if first else []) + [even, odd, neg, dec, neg_dec]
        return [(v,) for v in values]

    pos = _draw(ints, taken)
    # Both orderings of each pair separate symmetric functions from asymmetric ones.
    # Anchors are paired with a negative and a decimal as well as a positive whole number.
    pairs = ([(0, 0), (high, 0), (0, high), (1, high), (high, 1),
              (0, neg), (neg, 0), (0, dec), (dec, 0), (1, neg), (neg, 1)]
             + [(v, 1) for v in EXTREMES] + [(1, v) for v in EXTREMES]) if first else []
    pairs += [(even, odd), (odd, even), (neg, pos), (pos, neg), (dec, neg_dec), (neg_dec, dec)]
    return pairs


class Evidence:
    """
    What the agent has learned about one function: the outputs it has seen,
    the inputs that failed, and the formulas already shown to be wrong.
    """

    def __init__(self, func_name, num_args):
        self.func_name, self.num_args = func_name, num_args
        self.vars = ["x"] if num_args == 1 else ["x", "y"]
        self.observations = []   # Probes that worked - the DEFINED line of the prompt
        self.undefined = []      # inputs that failed - the UNDEFINED line
        self.refuted = []        # (formula, counterexamples) already proven wrong
        self.stage = -1          # how far the questioning has gone; -1 means not started
        self._seen = set()       # every input tried, so nothing is asked twice

    def gather(self, stage):
        """Tries a batch of inputs for this stage. Returns how many were new."""
        self.stage = max(self.stage, stage)
        gained = 0
        for inputs in choose_batch(stage, self.num_args):
            if inputs in self._seen:
                continue
            self._seen.add(inputs)
            result = probe(self.func_name, inputs)
            if result.defined:
                self.observations.append(result)
                gained += 1
            else:
                self.undefined.append(inputs)
        return gained

    def refute(self, expression, counterexamples):
        """Records a wrong formula and keeps the inputs that disproved it."""
        self.refuted.append((expression, counterexamples))
        for inputs, actual in counterexamples:
            if inputs not in self._seen:
                self._seen.add(inputs)
                self.observations.append(Probe(inputs, actual, True))


def _fmt(values):
    """Formats an input tuple or a single output for the prompt."""
    if not isinstance(values, tuple):
        values = (values,)
    parts = [str(int(v)) if isinstance(v, float) and v.is_integer() else f"{v:g}"
             if isinstance(v, float) else str(v) for v in values]
    return "|".join(parts)


def build_prompt(ev):
    """Turns everything learned so far into one self-contained prompt."""
    signature = ", ".join(ev.vars)
    lines = [f"Unknown function f({signature}). Work out what it does.", ""]
    lines.append("DEFINED: " + ", ".join(
        f"{_fmt(p.inputs)}\u2192{_fmt(p.output)}" for p in ev.observations))

    if ev.undefined:
        lines.append("UNDEFINED (f has no value for these inputs): "
                     + ", ".join(_fmt(i) for i in ev.undefined))
    for expression, wrong in ev.refuted:
        lines.append(f"REJECTED: `{expression}` disagrees with "
                     + ", ".join(f"f({_fmt(i)})={_fmt(a)}" for i, a in wrong[:4]))

    lines += ["",
              f"Give one Python expression for f using only {signature}, math and builtins.",
              "Reply with EXACTLY one line:\nEXPRESSION: <expression>"]
    return "\n".join(lines)


def parse_hypothesis(text):
    """Pulls the formula out of the reply, or None if there isn't one."""
    for line in (text or "").splitlines():
        if line.startswith("EXPRESSION:"):
            return line.split(":", 1)[1].strip().strip("`")
    return None


def ask_llm(prompt):
    """
    Sends one prompt. Returns (content, tokens). Content is None when the model spent
    the whole cap thinking and wrote nothing, asking again would just cost the same.
    """
    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=MAX_TOKENS)
    choice = response.choices[0]
    tokens = response.usage.total_tokens
    content = choice.message.content or ""
    if choice.finish_reason == "length" and not content.strip():
        print(f"     (no answer: the {MAX_TOKENS} token cap went on reasoning)")
        return None, tokens
    return content, tokens


SAFE_BUILTINS = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow,
                 "int": int, "float": float, "sum": sum, "len": len, "range": range}
MATH_NAMES = {name for name in dir(math) if not name.startswith("_")}


def is_safe(expression):
    """
    Allows a dot only in math.<name> and in .is_integer(). Any other dot is refused, because
    dots are how a formula could climb from a plain value to files or system commands.
    """
    for node in ast.walk(ast.parse(expression, mode="eval")):
        if isinstance(node, ast.Attribute) and node.attr != "is_integer":
            on_math = isinstance(node.value, ast.Name) and node.value.id == "math"
            if not (on_math and node.attr in MATH_NAMES):
                return False
    return True


def matches(expression, var_names, inputs, actual):
    """
    Runs the formula on one input and says whether it gives the real answer.
    A broken or unsafe formula never crashes, it just counts as "no match".
    """
    try:
        if not is_safe(expression):
            return False
        scope = {"__builtins__": SAFE_BUILTINS, "math": math, **dict(zip(var_names, inputs))}
        return math.isclose(float(eval(expression, scope)), float(actual), **TOLERANCE)
    except Exception:
        return False


def verify(expression, ev):
    """
    Checks a formula against everything seen so far plus fresh inputs it has never been shown.
    Uses no API tokens.
    """
    if not expression:
        return False, []
    checked = {p.inputs for p in ev.observations}
    wrong = [(p.inputs, p.output) for p in ev.observations
             if not matches(expression, ev.vars, p.inputs, p.output)]
    for stage in range(ev.stage + 1):
        for inputs in choose_batch(stage, ev.num_args):
            if inputs in checked:          # already covered above; keeps counterexamples unique
                continue
            checked.add(inputs)
            result = probe(ev.func_name, inputs)
            if result.defined and not matches(expression, ev.vars, inputs, result.output):
                wrong.append((inputs, result.output))
    return not wrong, wrong


def deduce_function(func_name, num_args):
    """Works out one function. Returns (expression, verified, tokens)."""
    ev = Evidence(func_name, num_args)
    ev.gather(0)

    tokens, best, calls = 0, None, 0
    for _ in range(MAX_LLM_CALLS):
        content, used = ask_llm(build_prompt(ev))
        tokens += used
        calls += 1
        if content is None:
            break

        expression = parse_hypothesis(content)
        if expression:
            best = expression
            ok, wrong = verify(expression, ev)
            if ok:
                print(f"  -> confirmed after {calls} call(s), "
                      f"{len(ev.observations)} observations")
                return expression, True, tokens
            # A wrong formula is evidence too: it goes into the next prompt.
            ev.refute(expression, wrong)

        # Always add data before asking again, so no prompt is ever sent twice.
        ev.gather(ev.stage + 1)

    print(f"  -> WARNING: not confirmed after {calls} call(s)")
    return best, False, tokens


FUNCTIONS = [("func_1", 1), ("func_2", 1), ("func_3", 1),
             ("func_4", 2), ("func_5", 2), ("func_6", 2)]


def run_agent():
    results, total = {}, 0
    for func_name, num_args in FUNCTIONS:
        print(f"\n=== Working out a function of {num_args} argument(s) ===")
        expression, verified, tokens = deduce_function(func_name, num_args)
        total += tokens
        signature = "x" if num_args == 1 else "x, y"
        print(f"def revealed_function({signature}): return {expression}"
              f"{'' if verified else '  # NOT confirmed'}")
        results[func_name] = (expression, verified)

    print(f"\nConfirmed {sum(ok for _, ok in results.values())}/{len(FUNCTIONS)}. "
          f"Total tokens: {total}")
    return results


if __name__ == "__main__":
    run_agent()