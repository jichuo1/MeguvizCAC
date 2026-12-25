from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from meguviz_cac.paradiseloop_sequence import sequence_logits
from tools.native_paradiseloop.training_io import (
    find_trainer,
    read_artifact,
    run_scores,
    score_joint_texts,
    score_texts,
    write_pack,
)


ROOT = Path(__file__).resolve().parents[1]


class NativeReadoutTests(unittest.TestCase):
    def test_short_share_reallocates_one_calibration_budget(self):
        exe = find_trainer(ROOT)
        if not exe:
            self.skipTest("build pl_train for native calibration")
        fit = [("今天在家听了两遍" if i % 2 else "嗯") + chr(0x4E00 + i % 23) for i in range(120)]
        background = [
            ("路过" if i % 2 else "用相同录音音量位置对比前后两次试听结果差别很小") + chr(0x4E50 + i)
            for i in range(240)
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack, model = root / "rows", root / "model"
            write_pack(
                pack,
                fit + background,
                [i % 2 for i in range(120)] + [0] * 240,
                [i % 3 for i in range(120)] + [3] * 60 + [4] * 180,
                with_style=True,
            )
            for share in (0, 65, 100):
                subprocess.run(
                    [str(exe), "source", str(pack), str(model), "--short-share", str(share)],
                    capture_output=True,
                    check=True,
                )
                saved = read_artifact(model)
                parent = saved["recall"]["parent"]["policy"]
                self.assertLessEqual(parent["actual"], parent["budget"])
                if share == 0:
                    self.assertEqual(parent["lexical_alerts"], 0)
                actions = run_scores(exe, "source", model, pack, root / "score", True)
                for j, name in enumerate(("standard", "recall")):
                    rule = saved[name]["exit_rule"]
                    self.assertEqual(int(actions[-180:, j].sum()), rule["calibration_alerts"])
                    self.assertLessEqual(rule["calibration_alerts"], rule["budget"])

    def test_ordered_sum_is_independent_of_batch_shape(self):
        x = np.tile([1e16, 1.0, -1e16, 2.0], (17, 1))
        head = dict(columns=np.arange(4), coef=np.ones(4), bias=-2.0, ordered_sum=True)
        with patch("meguviz_cac.paradiseloop_sequence.sequence_features", return_value=x):
            scores = sequence_logits({"sequence": {}, "lm_linear": head}, ["a"] * len(x), ["lm_linear"])
        np.testing.assert_array_equal(scores["lm_linear"], np.zeros(len(x)))

    def test_standalone_training_and_atomic_failure(self):
        exe = find_trainer(ROOT)
        if not exe:
            self.skipTest("build pl_train for the native round-trip")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack, model = root / "rows", root / "model"
            fit = [("甲乙🤖" if i % 2 else "🐟听到了") + "哈" * (1 + i % 5) for i in range(120)]
            texts = fit + ["短句", "", "123", "甲乙", "🐟", "𠀀"] * 10
            y = [i % 2 for i in range(120)] + [0] * 60
            folds = [i % 3 for i in range(120)] + [3] * 30 + [4] * 30
            write_pack(pack, texts, y, folds, with_style=True)
            subprocess.run([str(exe), "source", str(pack), str(model)], check=True, capture_output=True)
            self.assertEqual(set(read_artifact(model)), {"standard", "recall"})
            prior = model.read_bytes()
            bad = root / "bad"
            bad.write_bytes(pack.read_bytes()[:-7])
            result = subprocess.run([str(exe), "source", str(bad), str(model)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(model.read_bytes(), prior)
            scores, actions = (
                run_scores(exe, "source", model, pack, root / "pred", flag) for flag in (False, True)
            )
            np.testing.assert_array_equal(
                actions, (scores >= 0) & np.array([bool(t) for t in texts])[:, None]
            )
            empty = root / "empty"
            write_pack(empty, [], [], [], with_style=True, scoring=True)
            self.assertEqual(run_scores(exe, "source", model, empty, root / "pred").shape, (0, 2))

            promo, promo_pack = root / "promo", root / "promo.train"
            write_pack(promo_pack, texts, y, [0] * 120 + [4] * 60, groups=list(range(len(texts))))
            subprocess.run([str(exe), "promo", str(promo_pack), str(promo)], check=True, capture_output=True)
            raw = [
                "",
                "ß🐟",
                "回复 @名字：试一试",
                "甲" * 127,
                "乙" * 128,
                "丙" * 129,
                "甲" * 127 + "\n\n尾句",
                "全角Ａ" + "跳格 " * 105 + " 私信我",
                "ß🐟",
            ]
            for action in (False, True):
                for batch in (raw, []):
                    source, promotion, work = score_joint_texts(
                        exe, model, promo, batch, action, root, measure=True
                    )
                    expected = score_texts(exe, "source", model, batch, action, root)
                    np.testing.assert_array_equal(source, expected)
                    np.testing.assert_array_equal(
                        promotion, score_texts(exe, "promo", promo, batch, action, root)
                    )
                    for j, name in enumerate(("standard", "recall")):
                        only = score_texts(exe, "source", model, batch, action, root, profile=name)
                        np.testing.assert_array_equal(only[:, 0], expected[:, j])
                    self.assertLessEqual(work["shared_positions"], work["source_positions"])
                    if batch:
                        self.assertGreater(work["full_positions"], work["source_positions"])


if __name__ == "__main__":
    unittest.main()
