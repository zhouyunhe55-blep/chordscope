import json
from pathlib import Path
import tempfile
import unittest
import io
from unittest.mock import patch
from prepare_clips import file_hash
from score_intervals import score
from prepare_clips import resolve_audio
from run_benchmark import run

class OfflineTests(unittest.TestCase):
    def test_duration_not_event_count(self):
        ref=[dict(start=0,end=9,label='C:maj'),dict(start=9,end=10,label='G:maj')]
        result=score(ref,[dict(start=0,end=10,label='C:maj')],10)
        self.assertEqual(result['score'],.9)

    def test_gaps_unknown_and_missing_prediction(self):
        ref=[dict(start=1,end=3,label='C:maj'),dict(start=4,end=5,label='X')]
        result=score(ref,[dict(start=1,end=2,label='C:maj')],6)
        self.assertEqual(result['score'],.5)
        self.assertEqual(result['coverage'],.5)
        self.assertEqual(result['unannotated_seconds'],3)
        self.assertEqual(result['excluded_unknown_reference_seconds'],1)
        self.assertIsNone(score([],[],1)['score'])

    def test_bad_intervals(self):
        for events in [[dict(start=0,end=float('nan'),label='C')],[dict(start=0,end=2,label='C'),dict(start=1,end=3,label='G')]]:
            with self.assertRaises(ValueError):score(events,[],3)

    def test_mock_model_and_resume(self):
        class Reply(io.BytesIO):
            status = 200
        class Client:
            def __init__(self): self.calls = 0
            def open(self, request, timeout):
                if isinstance(request, str): return Reply(b'{}')
                self.calls += 1
                return Reply(b'{"text":"[0s] C5"}')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'clip.wav';audio.write_bytes(b'fixture')
            row=dict(processed_audio=str(audio),output_sha256=file_hash(audio),start=0,end=1,recording_id='fixture')
            manifest=root/'clips.jsonl';manifest.write_text(json.dumps(row)+'\n')
            client=Client()
            with patch('run_benchmark.urllib.request.build_opener',return_value=client):
                run(manifest,root/'out','http://unused','fixture-revision',True)
                run(manifest,root/'out','http://unused','fixture-revision',True)
            self.assertEqual(client.calls,1)
            prediction=json.loads(next((root/'out').glob('*.prediction.json')).read_text())
            self.assertEqual(prediction['chords'][0]['label'],'C:5')
            self.assertEqual(prediction['quality_status'],'needs_review')

    def test_path_escape(self):
        with self.assertRaises(ValueError):resolve_audio(Path('/tmp/root'), '../secret.wav')

    def test_dry_run_makes_no_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest=root/'clips.jsonl'
            manifest.write_text(json.dumps({'processed_audio':'does-not-exist'})+'\n')
            result=run(manifest,root/'run','http://127.0.0.1:1','unverified')
            self.assertEqual(result['model_requests'],0)
            self.assertEqual(list((root/'run').glob('*.prediction.json')),[])

if __name__=='__main__':unittest.main()
