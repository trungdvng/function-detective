"""
test_offline.py

Tests the agent without making a single API call, by faking the model's replies.
Run with:  python test_offline.py
"""

import contextlib, io, math, os
from unittest.mock import patch, MagicMock

import agent


# The real answers, used only to check the agent's machinery. 
# They stand in for what a perfect model would reply; the agent itself never sees them.
TRUTH = {
    "func_1": "4*x - 9",
    "func_2": "x**3 - 2*x",
    "func_3": "math.log(x, 2)",
    "func_4": "3*x - y",
    "func_5": "(x+y)**2 - x*y",
    "func_6": "math.gcd(int(x), int(y)) if x == int(x) and y == int(y) else -1",
}


def reply(text, finish_reason="stop", tokens=1200):
    """Builds a fake API response shaped like the real one."""
    response = MagicMock()
    response.choices[0].message.content = text
    response.choices[0].finish_reason = finish_reason
    response.usage.total_tokens = tokens
    return response


def test_all_six_confirm_on_first_call():
    """A correct formula should be confirmed immediately, with no wasted calls."""
    for func_name, num_args in agent.FUNCTIONS:
        with patch.object(agent.client.chat.completions, "create") as call:
            call.return_value = reply(f"EXPRESSION: {TRUTH[func_name]}")
            expression, verified, _ = agent.deduce_function(func_name, num_args)
            assert verified, f"{func_name}: correct formula not confirmed ({expression})"
            assert call.call_count == 1, f"{func_name}: took {call.call_count} calls"
    print("PASS: all six confirm on the first call")


def test_wrong_formula_then_correct():
    """A wrong formula should be caught locally and retried, not accepted."""
    with patch.object(agent.client.chat.completions, "create") as call:
        call.side_effect = [reply("EXPRESSION: x**2"),      # wrong
                            reply("EXPRESSION: 4*x - 9")]   # right
        _, verified, _ = agent.deduce_function("func_1", 1)
        assert verified
        assert call.call_count == 2
    print("PASS: wrong formula rejected, retry accepted")


def test_gives_up_after_the_call_cap():
    """A model that is never right should stop at MAX_LLM_CALLS, not loop forever."""
    with patch.object(agent.client.chat.completions, "create") as call:
        call.return_value = reply("EXPRESSION: x")
        expression, verified, _ = agent.deduce_function("func_1", 1)
        assert not verified
        assert expression == "x", "the last guess should still be returned"
        assert call.call_count == agent.MAX_LLM_CALLS
    print(f"PASS: gives up after {agent.MAX_LLM_CALLS} calls, keeps the best guess")


def test_no_output_abandons_immediately():
    """If the whole token cap goes on thinking, retrying would cost the same again."""
    with patch.object(agent.client.chat.completions, "create") as call:
        call.return_value = reply("", finish_reason="length", tokens=agent.MAX_TOKENS)
        _, verified, tokens = agent.deduce_function("func_1", 1)
        assert not verified
        assert call.call_count == 1, f"wasted {call.call_count} calls on a silent model"
        assert tokens == agent.MAX_TOKENS
    print("PASS: a silent reply costs one call, not four")


def test_truncated_but_usable_reply_is_kept():
    """Cut off after a complete answer is still a complete answer."""
    with patch.object(agent.client.chat.completions, "create") as call:
        call.return_value = reply("EXPRESSION: 4*x - 9", finish_reason="length")
        _, verified, _ = agent.deduce_function("func_1", 1)
        assert verified
        assert call.call_count == 1
    print("PASS: truncated reply with a usable answer is not thrown away")


def test_empty_reply_does_not_crash():
    """content can come back as None; parsing must survive it."""
    with patch.object(agent.client.chat.completions, "create") as call:
        call.return_value = reply(None, finish_reason="length")
        expression, verified, _ = agent.deduce_function("func_1", 1)
        assert expression is None and verified is False
    assert agent.parse_hypothesis(None) is None
    assert agent.parse_hypothesis("no formula here") is None
    print("PASS: empty and unparseable replies are handled")


def test_broken_formula_counts_as_mismatch():
    """A formula that errors or returns a non-number must not crash verification."""
    for broken in ["x**0.5",              # complex result on a negative input
                   "math.log(x)",         # errors outside the domain
                   "this is not python",  # syntax error
                   "1/0"]:                # runtime error
        assert agent.matches(broken, ["x"], (-4,), 1.0) is False, broken
    print("PASS: broken formulas count as mismatches, not crashes")


def test_sandbox_blocks_arbitrary_code():
    """
    eval runs model output, so it must be restricted. Each attack is paired with the value
    it gives when it does run, so an attack that gets through is a match and fails the test.
    """
    attacks = [("__import__('os').getpid()", os.getpid()),
               (f"len(open({agent.__file__!r}).read()) > 0", 1),
               ("len(().__class__.__base__.__subclasses__()) > 0", 1),
               ("len(math.__name__)", 4),
               # Reuses the name "math" for something else to reach the running program.
               ("[[len(math.f_globals) > 0 for math in [math.gi_frame]][0]"
                " for math in [(i for i in [1])]][0]", 1)]
    for attack, value in attacks:
        assert eval(attack, {"math": math}) == value, f"attack no longer works: {attack}"
        assert agent.matches(attack, ["x"], (1,), value) is False, f"got through: {attack}"
    for ordinary, value in [("math.log2(x)", 2), ("1 if float(x).is_integer() else -1", 1)]:
        assert agent.matches(ordinary, ["x"], (4,), value), f"wrongly refused: {ordinary}"
    print(f"PASS: {len(attacks)} attacks blocked, ordinary formulas still run")


def test_function_name_never_reaches_the_prompt():
    """The assignment forbids the model knowing which function it is looking at."""
    for func_name, num_args in agent.FUNCTIONS:
        evidence = agent.Evidence(func_name, num_args)
        evidence.gather(0)
        prompt = agent.build_prompt(evidence)
        assert func_name not in prompt, f"{func_name} leaked into the prompt"
        assert "secret" not in prompt.lower()
    print("PASS: no function name appears in any prompt")


def test_batches_cover_the_needed_categories():
    """Every stage needs a decimal, a negative, and no repeated inputs."""
    for stage in (0, 1):
        for num_args in (1, 2):
            batch = agent.choose_batch(stage, num_args)
            values = [v for inputs in batch for v in inputs]
            where = f"stage {stage}, {num_args} arg(s)"
            assert any(not float(v).is_integer() for v in values), f"{where}: no decimal"
            assert any(v < 0 for v in values), f"{where}: no negative"
            assert len(set(batch)) == len(batch), f"{where}: duplicate inputs"
    print("PASS: every batch covers decimals, negatives, and has no duplicates")


def test_anchors_are_paired_with_every_category():
    """
    It is not enough for a negative to appear somewhere in the batch. Each anchor must
    be tested ALONGSIDE a negative and a decimal, or a formula can special-case the
    anchor and still pass. This is what let a wrong gcd answer through once.
    """
    batch = agent.choose_batch(0, 2)
    for anchor in (0, 1):
        with_anchor = [p for p in batch if anchor in p]
        partners = [v for p in with_anchor for v in p if v != anchor]
        assert any(v < 0 for v in partners), f"anchor {anchor} never paired with a negative"
        assert any(not float(v).is_integer() for v in partners), \
            f"anchor {anchor} never paired with a decimal"
    print("PASS: anchors are paired with negatives and decimals, not just positives")


def test_overfitted_formula_is_rejected():
    """
    A formula can be right on every input it was shown and wrong elsewhere. This one
    special-cases zero: correct for (10, 0) and (0, 0), wrong for (0, -10) and (3.5, 0).
    Verification must catch it.
    """
    overfitted = ("x + y if x == 0 or y == 0 else "
                  "math.gcd(int(x), int(y)) if x == int(x) and y == int(y) else -1")
    evidence = agent.Evidence("func_6", 2)
    evidence.gather(0)
    ok, wrong = agent.verify(overfitted, evidence)
    assert not ok, "a formula that special-cases zero slipped through verification"
    truth = "math.gcd(int(x), int(y)) if x == int(x) and y == int(y) else -1"
    assert agent.verify(truth, evidence)[0], "the real formula was wrongly rejected"
    print(f"PASS: overfitted formula caught at {[w[0] for w in wrong][:3]}")


def test_counterexamples_are_unique():
    """Duplicated counterexamples would waste prompt tokens."""
    evidence = agent.Evidence("func_1", 1)
    evidence.gather(0)
    _, wrong = agent.verify("x * 2", evidence)
    inputs = [w[0] for w in wrong]
    assert len(inputs) == len(set(inputs)), f"{len(inputs)} found, {len(set(inputs))} distinct"
    print(f"PASS: {len(inputs)} counterexamples, all distinct")


def test_probe_hides_the_error_message():
    """A failed call must report only that it failed, never why."""
    failed = agent.probe("func_3", (-5,))
    assert failed.defined is False and failed.output is None
    assert agent.probe("func_3", (8,)).defined is True
    print("PASS: failed calls report no error detail")


TESTS = [
    test_all_six_confirm_on_first_call,
    test_wrong_formula_then_correct,
    test_gives_up_after_the_call_cap,
    test_no_output_abandons_immediately,
    test_truncated_but_usable_reply_is_kept,
    test_empty_reply_does_not_crash,
    test_broken_formula_counts_as_mismatch,
    test_sandbox_blocks_arbitrary_code,
    test_function_name_never_reaches_the_prompt,
    test_batches_cover_the_needed_categories,
    test_anchors_are_paired_with_every_category,
    test_overfitted_formula_is_rejected,
    test_counterexamples_are_unique,
    test_probe_hides_the_error_message,
]


def run(test):
    """Runs one test, hiding the agent's own progress output unless it fails."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            test()
    except Exception:
        print(buffer.getvalue(), end="")   # show the agent output that led to the failure
        raise
    for line in buffer.getvalue().splitlines():
        if line.startswith("PASS"):
            print(line)


if __name__ == "__main__":
    for test in TESTS:
        run(test)
    print(f"\nAll {len(TESTS)} offline tests passed. No API calls were made.")