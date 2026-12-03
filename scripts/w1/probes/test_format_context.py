import unittest
from format_context import ARMS, Context, audit, parse, render


class FormatContextTest(unittest.TestCase):
    def test_exact_native_parity_and_all_arm_content(self):
        contexts = [Context("Pick the red cube.", "picked 2 times", "none"),
                    Context("Replay the demonstration.", "none", "in the video: moved left, then moved right"),
                    Context("Move the box.", "unknown", "red cube at <95, 88>"),
                    Context('Pick "it".', "", "the robot's \\ marker; 红色")]
        for context in contexts:
            self.assertEqual(render(context, "native"), "%s\nprogress: %s\nmemory: %s" %
                             (context.instruction, context.progress, context.memory))
            for arm in ARMS:
                self.assertEqual(parse(render(context, arm), arm), context)

    def test_no_instructions_calls_or_extra_facts_in_code(self):
        for body in ["context = dict(progress='none', memory='none')",
                     "context = {'progress':'none', 'memory':'none'}; move_robot()",
                     "context = {'progress':'none', 'memory':'none', 'plan':'open door'}",
                     "context = {'progress':'none', 'progress':'done', 'memory':'none'}",
                     "other = {'progress':'none', 'memory':'none'}"]:
            with self.assertRaises((ValueError, TypeError)):
                parse("Task.\n" + body, "code-python")

    def test_no_silent_normalization_of_none_unknown_or_empty(self):
        self.assertEqual(len({Context("Task.", x, x).digest() for x in ("none", "unknown", "")}), 3)
        with self.assertRaises(ValueError):
            Context("Task.", "first\nsecond", "none")
        with self.assertRaises(ValueError):
            parse('Task.\n{"progress":"none","progress":"done","memory":"none"}', "structured-json")

    def test_overflow_blocks_the_comparison_without_substitution(self):
        c = Context("Task.", "none", "unknown")
        # A synthetic counter tests the gate, not the production tokenizer.
        report = audit(c, len, len(render(c, "native")))
        self.assertFalse(report["all_arms_fit"])
        for arm in ARMS:
            self.assertEqual(report["arms"][arm]["text"], render(c, arm))
        self.assertIsNone(audit(c)["all_arms_fit"])


if __name__ == "__main__":
    unittest.main()
