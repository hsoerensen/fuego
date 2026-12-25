#!/usr/bin/env python3
"""Unit tests for FIRE answer extraction in scripts/eval_broad.py."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_broad  # noqa: E402


class TestExtractChoice(unittest.TestCase):
    def test_standard_boxed_forms(self):
        self.assertEqual(eval_broad.extract_choice(r"Thus \boxed{B}.", "ABCD"), "B")
        self.assertEqual(eval_broad.extract_choice(r"Result: \boxed{(C)}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\(\boxed{\text{A}}\)", "ABCDEFGHIJ"), "A")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\textbf{H}}\]", "ABCDEFGHIJ"), "H")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\mathrm{(D)}}\]", "ABCD"), "D")

    def test_boxed_letter_with_option_text(self):
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{(A)\ 4}\]", "ABCDEFGHIJ"), "A")
        self.assertEqual(eval_broad.extract_choice(r"\[\boxed{\text{(B) }0.19634}\]", "ABCDEFGHIJ"), "B")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(C) -4.5}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{C) 2.8108}", "ABCDEFGHIJ"), "C")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{\text{Option G}}", "ABCDEFGHIJ"), "G")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{Choice (F)}", "ABCDEFGHIJ"), "F")

    def test_uses_last_valid_boxed_choice(self):
        text = r"First we check \boxed{E = mc^2}, then conclude \boxed{\text{(B) }0.19634}."
        self.assertEqual(eval_broad.extract_choice(text, "ABCDEFGHIJ"), "B")

    def test_rejects_math_expressions_and_english_words(self):
        self.assertEqual(eval_broad.extract_choice(r"\boxed{E = mc^2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{A + B = 5}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A)+B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(B)^2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) = 2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) + B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A) - B}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{(A)\times 2}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{\text{An apple}}", "ABCDEFGHIJ"), "")
        self.assertEqual(eval_broad.extract_choice(r"\boxed{D/2}", "ABCD"), "")

    def test_fallback_patterns(self):
        self.assertEqual(eval_broad.extract_choice("Therefore the final answer is **C**.", "ABCD"), "C")
        self.assertEqual(eval_broad.extract_choice("Reasoning...\n(D)", "ABCD"), "D")


if __name__ == "__main__":
    unittest.main()
