# The Function Detective

An LLM agent that works out six secret Python functions from input → output observations only.

Think of a guessing game. The agent may put numbers into a function and see what comes out, but it never sees the code.
It shows those results to a language model, asks for a formula, and then tests that formula on new numbers before accepting it.

I built this as a take-home programming assignment. It runs in the terminal; there is no web page.

## Setup

Written for Python 3.13; the offline tests also pass on Python 3.15. On macOS or Linux:

```bash
git clone https://github.com/trungdvng/function-detective.git
cd function-detective
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then create a file called `.env` in the same folder (gitignored, never committed):

```
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_ENDPOINT=https://your-resource.cognitiveservices.azure.com/
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
```

The offline tests need this file too, but the placeholder values above are enough for them.
The real run needs your own Azure OpenAI endpoint, key and deployment.

## Running

```bash
python test_offline.py    # 14 tests, no API calls, free
python agent.py           # the real run, uses your API key
```

`test_offline.py` fakes the model's replies, so it checks the whole agent without spending tokens.
It prints one `PASS` line per test and ends with:

```
All 14 offline tests passed. No API calls were made.
```

## The six functions

|          | args | difficulty | implementation                         |
| ---      | ---  | ---        | ---                                    |
| `func_1` | 1    | easy       | `4 * x - 9`                            |
| `func_2` | 1    | medium     | `x**3 - 2 * x`                         |
| `func_3` | 1    | hard       | `math.log(x, 2)` — undefined for x ≤ 0 |
| `func_4` | 2    | easy       | `3 * x - y`                            |
| `func_5` | 2    | medium     | `(x + y)**2 - x * y`                   |
| `func_6` | 2    | hard       | `math.gcd(x, y)`, −1 for non-integers  |

The two hard ones are hard differently: `func_3` has a domain the agent must discover,
`func_6` is number-theoretic with a non-integer branch.

## Approach

A gather → ask → verify loop per function.

**Gather.** Before spending anything, call the function with varied inputs: anchors `0, 1, -1`,
one value per category (even, odd, negative, decimal), and the extremes `±0.5` and `±1000`.
Two-argument functions also get each argument isolated and every mixed pair in both orderings,
which separates symmetric functions from asymmetric ones. Inputs the function can't handle are kept too, not discarded.

**Ask.** All evidence goes into one self-contained prompt. Each API call is stateless, so everything is restated every time.

**Verify.** The model's answer is a claim. The agent tests it against every observation it has plus a fresh batch the model has never seen.
This costs no tokens, so it is exhaustive.
The answer is code written by a model, so it is checked before it runs: only `math` and a few basic number functions are allowed.

**Feed back.** A formula that fails is put in the next prompt along with the inputs that broke it, so the model won't offer it again.
More inputs are also tested before each retry, so the same question is never asked twice.

The agent stops when a formula survives verification.
That is what "confident" means here, decided by evidence, not by asking the model how sure it feels.

A prompt looks like this, and contains nothing but observations:

```
Unknown function f(x). Work out what it does.

DEFINED: 1→0, 0.5→-1, 1000→9.96578, 2→1, 3→1.58496, 4.4→2.1375
UNDEFINED (f has no value for these inputs): 0, -1, -0.5, -1000, -9, -4.1

Give one Python expression for f using only x, math and builtins.
Reply with EXACTLY one line:
EXPRESSION: <expression>
```

## Results

`Confirmed 6/6. Total tokens: 3150` — one call per function, using `gpt-5.6-luna` on Azure OpenAI.
Each answer was checked against the real function on 50,000 random inputs: no mismatches.

Two answers are correct but written differently from the source:
`math.log2(x)` for `math.log(x, 2)`, and `x**2 + x*y + y**2` for `(x + y)**2 - x * y`.
Exact comparison would reject both, which is why verification uses a tolerance.

## Design notes

**Verification is free, API calls are not.**
So the agent gathers aggressively and verifies exhaustively, while asking the model as rarely as possible.

**`rel_tol=1e-12`.** Some tolerance is unavoidable — `math.log2(x)` and `math.log(x, 2)`
are both correct but not bit-identical, and two correct formulas can differ by 2.4e-7 at large values.
But `1e-9` allows a gap of 1.0 at outputs near 1e9, enough for an off-by-one to pass. 1e-12 accepts real answers and rejects wrong ones.

**Extremes sit outside the sampling ranges.** Random values come from 1–10, then 11–100.
`0.5` and `1000` are outside both on purpose: formulas that agree on ordinary numbers might come apart on very small and very large ones.

**No per-function special-casing.** 
Nothing branches on which function is being tested.
The names appear only in the `FUNCTIONS` list that drives the loop.

## Constraints

| constraint         | how it is met                                                                                                                                                 |
| ---                | ---                                                                                                                                                           |
| No function name   | The name is never put into a prompt, it appears only in the `FUNCTIONS` list that drives the loop. Asserted by `test_function_name_never_reaches_the_prompt`. |
| No internals       | The agent calls the functions and never reads their source. A failed call reports only that it failed, since `"math domain error"` would hint at the code.    |
| Input–output only  | The prompt carries no hints about what kind of formula to look for. Every line in it is the result of a real call.                                            |
| Dynamic iterations | No fixed call count. Stops as soon as a formula verifies, capped at 4 per function to bound spend.                                                            |

## Files

- `secret_functions.py`: the six functions to guess
- `agent.py`: the agent
- `test_offline.py`: the tests, with faked model replies
- `requirements.txt`: the two packages it needs
- `TECHNOLOGY_USE.md`: how AI was used to build this

## Who wrote what

Claude wrote the code and the tests. I discussed the approach with it, reviewed each piece and checked the outputs.
[TECHNOLOGY_USE.md](TECHNOLOGY_USE.md) has the details, including where the AI was wrong.
In December 2026 I used Claude Code to tidy up this README, fix typos, and make the safety check on the model's formulas stricter, with a better test for it.
