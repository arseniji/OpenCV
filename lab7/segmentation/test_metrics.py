"""Meaningful metric and architecture tests using synthetic tensors only."""
import unittest
import numpy as np
from metrics import confusion, summarize, union_iou


class MetricsTest(unittest.TestCase):
    def test_void_never_enters_counts(self):
        cm=confusion(np.array([[17,255],[0,18]]),np.array([[17,3],[0,17]]))
        self.assertEqual(cm.sum(),3)
        self.assertAlmostEqual(summarize(cm)['metal_rails_iou'],1)
        self.assertAlmostEqual(summarize(cm)['class_iou'][17],.5)
        self.assertEqual(summarize(cm)['class_iou'][18],0)

    def test_absent_classes_are_not_perfect(self):
        cm=confusion(np.array([0,0]),np.array([0,0]))
        self.assertIsNone(summarize(cm)['class_iou'][17])
        self.assertIsNone(union_iou(cm,[17,18]))
        self.assertEqual(summarize(cm)['mean_iou'],1)

    def test_false_positive_absent_class_is_penalized(self):
        cm=confusion(np.array([0,0]),np.array([0,17]))
        self.assertAlmostEqual(summarize(cm)['mean_iou'],.25)

    def test_pooled_confusion_not_mean_per_image(self):
        a=confusion(np.array([0]),np.array([0]))
        b=confusion(np.zeros(99,dtype=int),np.ones(99,dtype=int))
        self.assertAlmostEqual(summarize(a+b)['pixel_accuracy'],.01)
        self.assertNotEqual(summarize(a+b)['pixel_accuracy'],.5)

    def test_all_void_has_no_score(self):
        self.assertIsNone(summarize(confusion(np.array([255]),np.array([0])))['mean_iou'])

    def test_shape_and_ids_rejected(self):
        with self.assertRaises(ValueError):confusion(np.array([19]),np.array([0]))
        with self.assertRaises(ValueError):confusion(np.array([0]),np.array([[0]]))

    def test_palette_class_ids_survive_resize(self):
        from PIL import Image
        from prepare import resize_integer_mask
        a=np.array([[0,17],[18,255]],np.uint8)
        image=Image.fromarray(a).convert("P")
        image.putpalette([i for v in range(256) for i in (255-v,v,128)])
        result=np.asarray(resize_integer_mask(image,(4,4)))
        np.testing.assert_array_equal(result, np.repeat(np.repeat(a,2,axis=0),2,axis=1))

    def test_unet_skip_dimensions(self):
        import torch
        from model import TinyUNet
        torch.set_num_threads(1)
        net=TinyUNet()
        self.assertEqual(tuple(net(torch.rand(1,3,31,53)).shape),(1,19,31,53))


if __name__=='__main__':unittest.main()
