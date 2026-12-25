import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from meguviz_cac import paradiseloop_precision as precision
from meguviz_cac import paradiseloop_sequence as sequence
from tools.paradiseloop_precision_exits import apply, fit_rule


class PrecisionArchitectureTest(unittest.TestCase):
    def test_sequence_keeps_order_and_resets_context_between_comments(self):
        texts = ["aabb"] * 10 + ["abab"] * 10
        labels = [0] * 10 + [1] * 10
        model = sequence.train_sequence(texts, labels)
        inputs = ["aabb", "abab", "", "陌生字"]
        batch = sequence.sequence_features(model, inputs)
        singles = np.vstack([sequence.sequence_features(model, [t]) for t in inputs])
        np.testing.assert_allclose(batch, singles, atol=1e-12)
        self.assertAlmostEqual(batch[0, 0], batch[1, 0])
        self.assertLess(batch[0, 24], batch[1, 24])
        self.assertTrue(np.isfinite(batch).all())

    def test_vectorized_interaction_omits_self_pairs(self):
        x = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, -1.0]])
        emb = np.array([[1.0, 0.2], [0.1, 2.0], [0.3, -0.4]])
        sign = np.array([1.0, -1.0])
        head = dict(linear=np.array([0.2, -0.1, 0.6]), embedding=emb, sign=sign)
        expected = x @ head["linear"]
        for i in range(3):
            for j in range(i):
                expected += x[:, i] * x[:, j] * np.sum(emb[i] * emb[j] * sign)
        np.testing.assert_allclose(sequence.factor_delta(head, csr_matrix(x)), 3 * np.tanh(expected / 3))

    def test_shared_budget_with_tied_negatives(self):
        anchor = np.repeat(np.arange(20, dtype=float), 3)
        reader = anchor[::-1].copy()
        support = np.arange(len(anchor)) % 18
        spec = dict(fraction=0.25, support=12, floor_quantile=0.8, keep_short=False)
        rule = fit_rule(spec, anchor, reader, support, 0.1, 18.0)
        decisions = apply(rule, anchor, reader, support)[0] >= 0
        self.assertLessEqual(decisions.sum(), 6)
        self.assertEqual(decisions.sum(), rule["calibration_alerts"])

    def test_bounded_fast_exit_preserves_alerts_and_empty_input(self):
        policy = dict(terms={"anchor": 0.5, "lm_linear": 0.5}, bound=1.0)
        package = dict(
            parent={},
            policy=policy,
            scales={"anchor": (0, 1), "lm_linear": (0, 1)},
            threshold=0.0,
            arm="test",
            exit_rule=dict(support=0, keep_short=False, strong_cut=4.0, floor=-99.0, reader_cut=0.0),
        )
        texts = ["", "负", "临", "正", "强"]
        anchor = np.array([-5.0, -1.001, -1.0, 1.0, 5.0])
        lookup = dict(zip(texts, [10.0, 10.0, 10.0, -10.0, -10.0]))

        def evidence(_package, subset, _linear, _wanted):
            return {"lm_linear": np.array([lookup[t] for t in subset])}

        with (
            patch.object(precision, "anchor_scores", return_value=(anchor, anchor)),
            patch.object(precision, "evidence", side_effect=evidence),
        ):
            dense = precision.visible_predict(package, texts)
            fast = precision.visible_predict(package, texts, actions_only=True)
        self.assertEqual([x["alert"] for x in dense], [x["alert"] for x in fast])
        self.assertEqual([x["alert"] for x in fast], [False, False, True, True, True])
        self.assertEqual(fast[2]["route"], "sequence")


if __name__ == "__main__":
    unittest.main()
