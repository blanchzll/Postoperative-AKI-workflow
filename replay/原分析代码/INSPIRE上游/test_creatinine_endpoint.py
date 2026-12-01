import unittest
from creatinine_endpoint import derive_endpoint as f
class EndpointTests(unittest.TestCase):
 def test_exact_relative_and_absolute_boundaries(self):
  self.assertEqual(f([(50,1),(201,1.5)],100,200,11000)["y_scr"],1)
  self.assertTrue(f([(50,1.1),(201,1.4)],100,200,11000)["absolute_criterion"])
  self.assertEqual(f([(50,1.1),(201,1.39)],100,200,11000)["y_scr"],0)
 def test_48h_observed_pairs(self):
  self.assertEqual(f([(50,1),(120,1),(3000,1.3)],100,200,11000)["y_scr"],1)
  self.assertEqual(f([(50,1),(119,1),(3000,1.3)],100,200,11000)["y_scr"],0)
 def test_old_baseline_not_absolute_48h(self):
  self.assertEqual(f([(-20000,1),(201,1.3)],100,200,11000)["y_scr"],0)
  self.assertEqual(f([(-20000,1),(201,1.5)],100,200,11000)["y_scr"],1)
 def test_missing_and_ambiguous_baseline_not_imputed(self):
  self.assertIsNone(f([(50,1)],100,200,11000)["y_scr"])
  self.assertIsNone(f([(40,.9),(50,1),(50,2),(201,3)],100,200,11000)["y_scr"])
  self.assertIsNone(f([(201,3)],100,200,11000)["y_scr"])
 def test_clock_and_duplicates(self):
  q=f([(50,1),(201,1),(201,1),(300,1),(301,5)],100,200,300)
  self.assertEqual(q["y_scr"],0);self.assertEqual(q["usable_post_n"],2)
  self.assertEqual(f([(-43100,1),(201,1.5)],100,200,11000)["y_scr"],1)
  self.assertIsNone(f([(-43101,1),(201,1.5)],100,200,11000)["y_scr"])
 def test_severity_and_observed_time(self):
  q=f([(50,1),(201,1.5),(250,2),(300,3)],100,200,11000)
  self.assertEqual(q["stage_scr"],3);self.assertEqual(q["first_observed_criterion_time"],201)
if __name__=="__main__":unittest.main(verbosity=2)
