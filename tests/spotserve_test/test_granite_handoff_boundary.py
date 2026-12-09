"""Only the validity of fixed-history comparison; not numerical GPU evidence."""

import unittest

from scripts.check_granite_handoff_boundary import compare_same_history, compare_layer_traces


class BoundaryComparisonTests(unittest.TestCase):
    def test_stops_at_first_different_token_without_comparing_different_histories(self):
        a = [{1: -.1, 2: -.2}, {3: -.30, 4: -.31}, {5: -.1, 6: -.2}]
        b = [{1: -.11, 2: -.21}, {4: -.30, 3: -.31}, {9: -.1, 8: -.2}]
        report = compare_same_history([1, 3, 5], a, [1, 4, 9], b)
        self.assertEqual(report["first_difference"], 1)
        self.assertEqual(len(report["same_history_steps"]), 2)
        self.assertAlmostEqual(report["same_history_steps"][1]["max_abs_common_logprob_difference"], .01)

    def test_missing_logprobs_rejected_not_treated_as_zero_error(self):
        with self.assertRaises(ValueError):
            compare_same_history([1], [], [1], [{1: -.1, 2: -.2}])

    def test_layer_comparison_requires_full_coverage(self):
        with self.assertRaisesRegex(ValueError, "all_32"):
            compare_layer_traces({"rows": {}}, {"rows": {}})

    def test_attention_precedes_MoE_and_later_different_history_is_excluded(self):
        def fixture():
            return {"rows": {f"{i:02d}.{component}": [
                {"input": [0.] * 1536, "output": [0.] * 1536},
                {"input": [float("nan")] * 1536, "output": [float("nan")] * 1536}]
                for i in range(32) for component in ("self_attn", "block_sparse_moe")}}
        source, target = fixture(), fixture()
        target["rows"]["00.self_attn"][0]["output"][0] = 1.
        target["rows"]["00.block_sparse_moe"][0]["output"][0] = 2.
        result = compare_layer_traces(source, target, same_history_steps=1)
        self.assertEqual(result["first_nonexact_component_per_step"][0]["component"], "00.self_attn")
        self.assertEqual(len(result["components"]), 64)
        self.assertEqual(result["excluded_steps_after_different_token"], 1)


if __name__ == "__main__":
    unittest.main()
