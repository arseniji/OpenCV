import unittest
from common import norm,distance,iou,parse_locations
from evaluate import row_metrics,summarize
class MetricTests(unittest.TestCase):
 def test_edit_distance(self):
  self.assertEqual(distance("kitten","sitting"),3);self.assertEqual(distance("","abc"),3)
 def test_normalization(self):
  self.assertEqual(norm("  ＡLOHA! "),"aloha");self.assertEqual(norm("0007"),"0007")
 def test_iou(self):
  self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1);self.assertEqual(iou([0,0,1,1],[2,2,3,3]),0)
 def test_location_axis_and_range(self):
  b=parse_locations("<loc0100><loc0200><loc0500><loc0600> label",1024,512)[0]
  self.assertEqual(b,[200.,50.,600.,250.]);self.assertEqual(parse_locations("unparsed answer",100,100),[])
 def test_missed_answer_not_dropped(self):
  task=dict(image_id="x",split="test",ocr_text="hello",answers=["hello"],word_bbox_xyxy=[0,0,10,10],object_bbox_xyxy=[0,0,20,20])
  row=row_metrics(task,{"ocr":"","vqa":"","word_grounding":[],"object_grounding":[]})
  self.assertEqual(summarize([row])["oracle_word_crop_CER"],1);self.assertEqual(row["vqa_exact"],0)
 def test_cer_can_exceed_one(self):
  task=dict(image_id="x",split="test",ocr_text="a",answers=["a"],word_bbox_xyxy=[0,0,10,10],object_bbox_xyxy=[0,0,20,20])
  row=row_metrics(task,{"ocr":"alphabet","vqa":"","word_grounding":[],"object_grounding":[]})
  self.assertGreater(summarize([row])["oracle_word_crop_CER"],1)
if __name__=="__main__":unittest.main()
