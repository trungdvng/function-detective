# Technology Use Statement

## Tools

**Claude Chat** — the only AI tool used for the assignment.

Added later: in December 2026, Claude Code tidied the README, fixed typos in this file,
and wrote a stricter safety check in `agent.py` with a new test for it.

## What I used it for

**Building.** I had Claude generate code one function at a time rather than a whole file, reviewing each piece before moving on.

**Reviewing.** The old `func_3` included rounding, which burned a lot of tokens and returned an overly complicated answer.
I asked Claude about this, it produced an issue list, then I worked through one item at a time.
Claude rewrote the code, I then asked for each function in the file to be explained back to me and simplified them.

## How it influenced the work

**Approach.** The core loop — gather, ask, verify, feed counterexamples back — came from me 
discussing with Claude to provide a general solution without complicating too much. It first suggested too case-specific fixes.
I eventually removed the rounding part in `func_3` since it was too complicated.

**Code.** Claude wrote all the code, I discussed approaches, reviewed syntax and comments, and checked whether the outputs were what I expected.

**Testing.** Claude wrote 14 offline tests in `test_offline.py`.

## How I reviewed and tested

Asked for explanations of every single function, checked for unnecessary code/comments, always try to remove redundancy and minimize the code.
Always asked when it stated something confidently that I didn't understand where it got it.
Claude sometimes just guesses but states as if there is a real evidence.

## Where the AI was wrong

**A prompt that leaked the answer key.** Claude included in the prompt "Consider polynomial, logarithmic,
exponential, trigonometric and number-theoretic forms." Two of those match my functions exactly,
because the list was written by something that had seen them. That breaks the input–output-only rule, so I removed it.

**A constant tuned to the answer key.** An earlier `func_3` used `round(...)`, and the agent had `CLUSTER = [0.05, ...]` to expose it, 
which derived from the derivative of the known implementation. This was one of the case-specific fixes that derived only for `func_3`.

**A bad design.** Claude's idea: 2 token caps, first cap is 8,000, only use the second cap 16,384 when the job is not done within the first cap.
But the low first cap saved nothing, the API has no memory, so the retry restarted from scratch: the first 8,000 tokens of thinking were paid for and thrown away, then redone.
That made the bad case cost 24,384 instead of 16,384. Collapsed to one cap, no retry.

**A test that claimed more than it checked.** `test_batches_cover_the_needed_categories` printed "PASS: every batch covers decimals, negatives, and has no duplicates".
They did — just never next to a zero, which was exactly the `func_6` blind spot.

## Representative prompts

> func_3 has issues (see the test run below). discuss

> slow down. first, what are the issues?

> why these numbers?

> you created this after looking at func_3's result?

> including this is not allowed, the agent should only know about inputs and outputs, not any suggestion

> why don't just add 0.5 and 1000 directly to the inputs set instead of creating them separately?

> make the comments very concise, keep only what is necessary

> check whole agent.py for correctness and coherent, no redundancy or unnecessary thing
