import unittest

from part_d_react_agent import _has_required_sections, run_agent


class ReActGuardrailTests(unittest.TestCase):
    def test_final_answer_requires_all_three_sections(self):
        complete = (
            "Confirmed - sourced facts\n"
            "Not confirmed - unavailable fact\n"
            "Tips - next step"
        )
        self.assertTrue(_has_required_sections(complete))
        self.assertFalse(_has_required_sections("Confirmed - sourced facts only"))

    def test_agent_rejects_a_nonpositive_iteration_limit(self):
        for max_steps in (0, -1, True):
            with self.subTest(max_steps=max_steps):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    run_agent("test", None, None, max_steps=max_steps)


if __name__ == "__main__":
    unittest.main()
