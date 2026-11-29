import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf
import torch
from training.models import make_model
from training.release import publish,_activate_directory
from training.predict import predict,load_artifact
from training.vocabulary import VERSION,QUALITIES

class ServingTests(unittest.TestCase):
    def fixture(self,root,complete=True,architecture='context-mlp-v1'):
        run=root/'run';run.mkdir()
        config=dict(architecture=architecture,feature_version='fft-chroma-bass-v1',vocabulary_version=VERSION,qualities=QUALITIES,context=2,hidden=96,implementation_sha256='fixture')
        state=dict(config=config,signature='fixture',best=.5,epoch=1,model=make_model(config,120).state_dict())
        torch.save(state,run/'best.pt')
        (run/'status.json').write_text(json.dumps(dict(state='completed' if complete else 'running')))
        (run/'summary.json').write_text(json.dumps(dict(signature='fixture',best_validation_loss=.5,epochs_completed=2,test_evaluated=False)))
        return run

    def test_root_relative_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);publish(self.fixture(root,architecture='root-relative-mlp-v2'),root/'model')
            audio=root/'audio.wav';sf.write(audio,np.zeros(24000),24000)
            result=predict(root/'model/current',audio)
            self.assertEqual(result['duration'],1)
            self.assertEqual(result['chords'][-1]['end'],1)

    def test_long_audio_batches_match_unbatched_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);publish(self.fixture(root),root/'model')
            audio=root/'song.wav';t=np.arange(round(65.35*24000))/24000
            signal=.1*np.sin(2*np.pi*np.where(t<30,261.63,np.where(t<60,392,329.63))*t)
            sf.write(audio,signal,24000)
            batched=predict(root/'model/current',audio,batch_frames=300)
            full=predict(root/'model/current',audio,batch_frames=100000)
            self.assertEqual(batched['chords'],full['chords'])
            self.assertEqual(batched['duration'],65.35)
            self.assertEqual(batched['chords'][0]['start'],0)
            self.assertEqual(batched['chords'][-1]['end'],65.35)
            for a,b in zip(batched['chords'],batched['chords'][1:]):self.assertEqual(a['end'],b['start'])
            with self.assertRaisesRegex(ValueError,'batch size'):predict(root/'model/current',audio,batch_frames=0)

    def test_incomplete_run_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,'not complete'):publish(self.fixture(root,False),root/'model')
            self.assertFalse((root/'model/current').exists())

    def test_directory_release_can_update_without_changing_previous_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=self.fixture(root);destination=root/'model'
            first=publish(run,destination)
            original=destination/'releases'/first['checkpoint_sha256']
            original_bytes=(original/'weights.pt').read_bytes()
            _activate_directory(destination,original)
            state=torch.load(run/'best.pt',weights_only=True)
            state['model']={key:value+.01 for key,value in state['model'].items()}
            torch.save(state,run/'best.pt')
            second=publish(run,destination)
            self.assertNotEqual(first['model_id'],second['model_id'])
            self.assertEqual(load_artifact(destination/'current')[1]['model_id'],second['model_id'])
            self.assertEqual((original/'weights.pt').read_bytes(),original_bytes)
            self.assertFalse(list(destination.glob('.current-*')))
            self.assertFalse(list(destination.glob('.previous-*')))

    def test_directory_release_preserves_unmanaged_user_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);destination=root/'model';manifest=publish(self.fixture(root),destination)
            final=destination/'releases'/manifest['checkpoint_sha256']
            _activate_directory(destination,final)
            sentinel=destination/'current/user-notes.txt';sentinel.write_text('keep')
            with self.assertRaisesRegex(ValueError,'Unexpected files'):
                _activate_directory(destination,final)
            self.assertEqual(sentinel.read_text(),'keep')
            self.assertEqual(load_artifact(destination/'current')[1]['model_id'],manifest['model_id'])

    def test_portable_cpu_inference_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=publish(self.fixture(root),root/'model')
            audio=root/'audio.wav';sf.write(audio,np.zeros(24000),24000)
            result=predict(root/'model/current',audio)
            self.assertEqual(result['model_id'],m['model_id'])
            self.assertEqual(result['chords'][0]['start'],0)
            self.assertEqual(result['chords'][-1]['end'],1)
            self.assertEqual(result['quality_status'],'needs_review')
            self.assertIn('bass_and_extensions_not_predicted',result['warnings'])
            for a,b in zip(result['chords'],result['chords'][1:]):self.assertEqual(a['end'],b['start'])
            sf.write(audio,np.zeros(22050),22050)
            with self.assertRaisesRegex(ValueError,'24 kHz'):predict(root/'model/current',audio)
            weights=root/'model/current/weights.pt';weights.write_bytes(weights.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):load_artifact(root/'model/current')

if __name__=='__main__':unittest.main()
