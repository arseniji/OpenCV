"""Tests of the edge cases that can distort reported quality or split integrity."""
import unittest
import numpy as np
from PIL import Image

from common import NearIndex, square_crop
from evaluate import scores
from prepare_ufpr import annotation
from prepare_svhn import choose_pool


class ProtocolTests(unittest.TestCase):
    def test_leading_zero_and_digit_vs_number(self):
        y = np.array([0, 2, 7, 8, 1])
        p = np.eye(10)[[0, 2, 7, 9, 1]]
        rows = [{"first": 0, "text": "02", "id": "a"},
                {"first": 2, "text": "78", "id": "b"},
                {"first": 4, "text": "1", "id": "c"}]
        s, _, nums = scores(y, p, rows)
        self.assertEqual(s["digit_accuracy"], .8)
        self.assertEqual(s["number_accuracy_multi"], .5)
        self.assertEqual(s["number_accuracy_all"], 2 / 3)
        self.assertEqual(nums[0]["prediction"], "02")
        self.assertEqual(s["confusion"][8][9], 1)

    def test_no_multi(self):
        s, _, _ = scores(np.array([4]), np.eye(10)[[4]], [{"first": 0, "text": "4", "id": "a"}])
        self.assertIsNone(s["number_accuracy_multi"])

    def test_near_index_hamming_boundary(self):
        idx = NearIndex()
        idx.insert(["0000000000000000"], "x")
        self.assertEqual(idx.find(["0001000100010000"]), {"x"})
        self.assertEqual(idx.find(["0001000100010001"]), set())

    def test_block_guard(self):
        cfg = {"seed": 8, "svhn": {"train": 500, "val": 100, "test": 80, "guard": 1, "block": 32}}
        names = {f"{n}.png" for n in range(1, 2001)}
        pools = choose_pool(names, "train", cfg)
        ids = {p: {int(n.split(".")[0])-1 for n in rows} for p, rows in pools.items()}
        self.assertFalse({n // 32 for n in ids["train"]} & {n // 32 for n in ids["val"]})
        self.assertFalse(ids["train"] & {n + d for n in ids["val"] for d in (-1, 1)})

    def test_ufpr_leading_zero(self):
        text = "camera: LG G3\nreading: 08687\nposition: 770 1575 687 174\n" + "\n".join(
            f"digit {i+1}: {804 + i*100} 1608 69 111" for i in range(5))
        digits, boxes = annotation(text)
        self.assertEqual(digits, "08687")
        self.assertEqual(boxes[0], [804, 1608, 69, 111])

    def test_crop_at_border(self):
        src = Image.new("RGB", (12, 16), (30, 40, 50))
        tile = square_crop(src, [0, 0, 4, 9])
        self.assertEqual(tile.shape, (32, 32, 3))
        self.assertTrue(np.all(tile == [30, 40, 50]))


if __name__ == "__main__":
    unittest.main()
