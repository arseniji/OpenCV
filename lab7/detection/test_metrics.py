import unittest
import numpy as np
from evaluate import iou,matches,summarize
class MetricTests(unittest.TestCase):
 def test_perfect_box_and_disjoint_box(self):
  self.assertAlmostEqual(float(iou([[0,0,10,10]],[[0,0,10,10]])[0,0]),1,places=6)
  self.assertEqual(float(iou([[0,0,10,10]],[[20,20,30,30]])[0,0]),0)
 def test_duplicate_predictions_cannot_claim_two_targets(self):
  gt=[[0,0,0,10,10]];pred=[[0,0,10,10,.9,0],[0,0,10,10,.8,0]]
  self.assertEqual(len(matches(gt,pred)),1)
 def test_wrong_class_is_not_a_match(self):
  self.assertEqual(matches([[0,0,0,10,10]],[[0,0,10,10,.9,1]]),[])
 def test_empty_predictions_are_valid(self):
  x=summarize([{'gt':[[0,0,0,10,10]],'predictions':[]}])
  self.assertEqual(x['mAP50'],0)
 def test_native_eval_coordinates_take_priority(self):
  x=summarize([{'gt':[[0,0,0,10,10]],'predictions':[],
                'eval_gt':[[0,0,0,10,10]],'eval_predictions':[[0,0,10,10,.9,0]]}])
  self.assertGreater(x['mAP50'],.99)
if __name__=='__main__':unittest.main()
