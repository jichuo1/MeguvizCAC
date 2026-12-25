import unittest

import numpy as np
import torch

from meguviz_cac.paradiseloop_recall import CharacterReader, style_route, support_counts, visible_source_text
from tools.paradiseloop_recall_refine import at_budget, calibrate
from tools.paradiseloop_recheck import normalize


class ParadiseRecallTest(unittest.TestCase):
    def test_normal_entry_matches_training_input(self):
        for text in ("", "  ＡＢＣ  ", "回复 @小明 :　这个[doge]？", "私信微信 abc123456", "👋\u200b重读" * 100):
            self.assertEqual(visible_source_text(text), normalize(text)[:128])

    def test_evidence_support_and_shared_alert_budget(self):
        texts = ["哈" * 80, "。。。。", "一二三四五六七八九十甲乙丙丁戊己庚"]
        policy = {"min_pairs": 16, "weight": 0.35}
        np.testing.assert_array_equal(style_route(policy, support_counts(texts), np.ones(3)), [False, False, True])
        self.assertGreater(at_budget(np.array([1.0, 1.0, 1.0, 0.0]), 2), 1.0)
        u = np.linspace(-3.0, 3.0, 100)
        support = np.tile([1, 20], 50)
        signed, active, cut = calibrate(policy, u, -u, support, np.ones(100, bool), 0.1)
        self.assertLessEqual(cut["actual"], cut["budget"])
        np.testing.assert_array_equal(signed[~active] >= 0, u[~active] >= cut["lex_cut"])

    def test_shared_readouts_ignore_right_padding(self):
        torch.manual_seed(1)
        net = CharacterReader().eval()
        with torch.inference_mode():
            single = net(torch.tensor([[4, 5, 6]]))
            batch = net(torch.tensor([[4, 5, 6, 0, 0], [0, 0, 0, 0, 0], [7, 8, 9, 5, 3]]))
        self.assertTrue(torch.isfinite(batch).all())
        torch.testing.assert_close(single[0], batch[0], rtol=0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
