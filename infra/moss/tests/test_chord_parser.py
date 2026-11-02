import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from chord_parser import parse_native,parse_json
class ChordParserTest(unittest.TestCase):
 def test_onsets_preserve_unknown_prefix_and_derive_end(self):
  chords,warnings=parse_native('[0.50s] C\n[2.00s] Am',4.0)
  self.assertEqual([(c['start'],c['end'],c['label']) for c in chords],[(0,0.5,'X'),(0.5,2,'C:maj'),(2,4,'A:min')])
  self.assertEqual(chords[-1]['end_source'],'audio_duration')
  self.assertIn('leading_unknown_region',warnings)
 def test_nonmonotonic_rejected(self):
  with self.assertRaises(ValueError): parse_native('[2s] C\n[1s] G',4)
 def test_outside_audio_rejected(self):
  with self.assertRaises(ValueError): parse_native('[4s] C',4)
 def test_unrecognized_text_not_silently_dropped(self):
  with self.assertRaises(ValueError): parse_native('[0s] C\nmissing chord here',4)
 def test_unsupported_label_keeps_raw_and_marks_unknown(self):
  chords,warnings=parse_native('[0s] C/E',4)
  self.assertEqual(chords[0]['label'],'X'); self.assertEqual(chords[0]['raw_label'],'C/E')
 def test_missing_json_label_fails(self):
  with self.assertRaises(ValueError): parse_json('{"chords":[{"start":0,"end":4}]}',4)
 def test_nonfinite_json_timestamp_rejected(self):
  with self.assertRaises(ValueError): parse_json('{"chords":[{"start":0,"end":NaN,"label":"C:maj"}]}',4)
if __name__=='__main__': unittest.main()
