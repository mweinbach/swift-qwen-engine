"""Fast offline checks for the paired evaluation, independent of CUDA and downloaded data."""
import contextlib
import hashlib
import io
from pathlib import Path
import runpy
import unittest

runner = runpy.run_path(str(Path(__file__).with_name("Evaluate-Quality.py")))
parse = runner["parse"]


class TestScorer(unittest.TestCase):
    def test_leading_choice_only(self):
        self.assertEqual(parse("arc", "**(C)** An explanation"), "C")
        self.assertEqual(parse("bbh", "B."), "B")
        self.assertIsNone(parse("arc", "All of the options"))
        self.assertIsNone(parse("bbh", "The constraints are (A) and (B)"))

    def test_final_number_only(self):
        self.assertEqual(parse("gsm8k", "First 5 then 2\n#### 3,456"), 3456)
        self.assertEqual(parse("gsm8k", "-42.00"), -42)
        self.assertIsNone(parse("gsm8k", "#### 1,00"))
        self.assertIsNone(parse("gsm8k", "#### 1\nI think 2."))

    def test_python_output(self):
        self.assertEqual(parse("crux", "[2, 'abc']"), (list, [2, "abc"]))
        self.assertEqual(parse("crux", "```python\n'abc'\n```"), (str, "abc"))
        self.assertNotEqual(parse("crux", "False"), parse("crux", "0"))
        self.assertIsNone(parse("crux", "print(2)"))
        self.assertIsNone(parse("crux", "[n for n in range(3)]"))

    def test_unchanged_total_can_hide_regressions(self):
        def answer(text, tokens):
            return dict(answer=text, digest=hashlib.sha256(tokens).hexdigest(),
                        stop="stop", generated=2, verifiedBlocks=1)

        keys = {"arc:1": "A", "arc:2": "B", "arc:3": "C"}
        prompts = [dict(id=uid) for uid in keys]
        runs = {
            "old": {"arc:1": answer("A", b"a"), "arc:2": answer("D", b"d"), "arc:3": answer("C", b"c")},
            "new": {"arc:1": answer("B", b"b"), "arc:2": answer("B", b"b"), "arc:3": answer("C", b"cc")},
        }
        with contextlib.redirect_stdout(io.StringIO()):
            report = runner["summarize"](prompts, keys, runs)["arc"]
        self.assertEqual(report["old"]["correct"], report["new"]["correct"])
        self.assertEqual(report["new"]["regressions"], ["arc:1"])
        self.assertEqual(report["new"]["improvements"], ["arc:2"])
        self.assertEqual(report["new"]["identical_answers"], 1)
        self.assertEqual(report["new"]["identical_tokens"], 0)
        with self.assertRaises(ValueError):
            runner["score"](prompts, keys, {})


if __name__ == "__main__":
    unittest.main()
