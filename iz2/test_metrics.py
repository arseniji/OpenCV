"""Small contract tests: rejections, leading zeros, insertions and undefined F1."""
import unittest
from metrics import align,summarize
class MetricsContracts(unittest.TestCase):
 def test_leading_zero(self):
  self.assertEqual(align('00123','123')['distance'],2)
 def test_insertions(self):
  a=align('012','0012');self.assertEqual(a['correct'],3);self.assertEqual(a['insertions'],1)
 def test_reject_is_not_free(self):
  r=[dict(id='a',reading='012',readable=True),dict(id='b',reading=None,readable=False)]
  m,_=summarize(r,[dict(id='a',text='012',unreadable=True),dict(id='b',text='',unreadable=True)])
  self.assertEqual(m['digit_accuracy'],0);self.assertEqual(m['reading_accuracy'],0);self.assertAlmostEqual(m['unreadable_f1'],2/3);self.assertEqual(m['coverage'],0)
 def test_no_positive_is_undefined(self):
  m,_=summarize([dict(id='a',reading='01',readable=True)],[dict(id='a',text='01',unreadable=False)])
  self.assertIsNone(m['unreadable_f1']);self.assertEqual(m['reading_accuracy'],1)
 def test_wrong_ids_rejected(self):
  with self.assertRaises(ValueError):summarize([dict(id='a',reading='1',readable=True)],[])
if __name__=='__main__':unittest.main()
