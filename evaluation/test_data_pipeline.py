import unittest
from plan_clips import plan
from prepare_data import selected

class DataPipelineTests(unittest.TestCase):
    def test_no_split_leakage_and_tail(self):
        row = dict(dataset='jazz',recording_id='a',work_id='a',split='test',style='jazz',audio='a.flac',audio_sha256='sha',duration=64,annotation=None,review_status='pending',reference_type='missing')
        clips = list(plan([row]))
        self.assertEqual([(x['start'],x['end']) for x in clips],[(0,30),(30,60)])
        self.assertTrue(all(x['split']=='test' and not x['eligible_for_formal_evaluation'] for x in clips))
        with self.assertRaises(ValueError):list(plan([row,row]))
        with self.assertRaises(ValueError):list(plan([row],0))

    def test_archive_scope_and_traversal(self):
        self.assertTrue(selected('RWC-CGJPR.zip','RWC_OpenAccess_WAV/RWC-G/RWC_G007.wav'))
        self.assertFalse(selected('RWC-CGJPR.zip','RWC_OpenAccess_WAV/RWC-G/RWC_G013.wav'))
        with self.assertRaises(ValueError):selected('JazzSAMBA-sync.zip','../../file')
        with self.assertRaises(ValueError):selected('JazzSAMBA-sync.zip','/absolute')

if __name__ == '__main__':unittest.main()
