import unittest

import numpy as np
import torch
from PIL import Image

from data import CONDITIONS, corruption
from metrics import summarize
from protocol import split_tracks
from train_baseline import Baseline


class ProtocolTests(unittest.TestCase):
    def test_group_split_reproducible_and_stratified(self):
        rows = [
            {"label": label, "group": f"{label}/{track}", "sample_id": f"{label}/{track}/{i}"}
            for label in range(3) for track in range(5) for i in range(3)
        ]
        train, val = split_tracks(rows)
        train2, val2 = split_tracks(list(reversed(rows)))
        groups = lambda split: {r["group"] for r in split}
        self.assertEqual(groups(train), groups(train2))
        self.assertEqual(groups(val), groups(val2))
        self.assertFalse(groups(train) & groups(val))
        self.assertEqual(len(val), 9)
        self.assertEqual({r["label"] for r in val}, {0, 1, 2})

    def test_metrics_and_confident_error_denominators(self):
        m, cm = summarize([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], [.98, .90, .8, .9, .89], 2, .90)
        np.testing.assert_array_equal(cm, [[1, 1], [1, 2]])
        self.assertAlmostEqual(m["accuracy"], .6)
        self.assertAlmostEqual(m["balanced_accuracy"], (.5 + 2 / 3) / 2)
        self.assertAlmostEqual(m["macro_f1"], (.5 + 2 / 3) / 2)
        self.assertAlmostEqual(m["confident_error_rate_all"], .2)
        self.assertAlmostEqual(m["confident_error_rate_among_errors"], .5)

    def test_no_errors(self):
        m, _ = summarize([0, 1], [0, 1], [1.0, .9], 2, .90)
        self.assertIsNone(m["confident_error_rate_among_errors"])
        self.assertEqual(m["confident_error_rate_all"], 0.)

    def test_fixed_corruptions(self):
        x = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        img = Image.fromarray(x)
        for name in CONDITIONS[1:]:
            first = corruption(img, name, "test/01000.ppm")
            second = corruption(img, name, "test/01000.ppm")
            self.assertEqual(first.size, img.size)
            self.assertEqual(first.tobytes(), second.tobytes())
            self.assertNotEqual(first.tobytes(), img.tobytes())
        np.testing.assert_array_equal(np.array(img), x)

    def test_model_contract(self):
        with torch.inference_mode():
            model = torch.jit.script(Baseline().eval())
            y = model(torch.zeros((2, 3, 64, 64)))
            self.assertEqual(tuple(y.shape), (2, 43))
            self.assertTrue(bool(y.isfinite().all()))


if __name__ == "__main__":
    unittest.main()
