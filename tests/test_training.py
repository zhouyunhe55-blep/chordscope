import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf
from training.vocabulary import encode,IGNORE,QUALITIES
from training.adapters import clean_intervals,assign_splits,digest,SCHEMA

class VocabularyTests(unittest.TestCase):
    def test_semantics_and_loss(self):
        a=encode('C:maj/3');b=encode('C:maj/E')
        self.assertEqual(a['canonical_key'],b['canonical_key']);self.assertEqual(a['bass_pc'],4)
        self.assertEqual(encode('C:6')['canonical_key'],encode('C:maj6')['canonical_key'])
        self.assertEqual(encode('Cb:maj')['root_pc'],11)
        self.assertEqual(encode('C:(1,5)/1')['quality_target'],QUALITIES.index('5'))
        self.assertEqual(encode('C:7(b9)')['quality_target'],QUALITIES.index('7'))
        self.assertIn('extensions_or_alterations_projected',encode('C:7(b9)')['losses'])
        self.assertEqual(encode('C:min(*b3,*5)')['quality_target'],IGNORE)
        self.assertEqual(encode('C:min(*b3,*5)')['root_target'],0)
        self.assertEqual(encode('C:7(b5,*5)')['relative_intervals'],[0,4,6,10])
        self.assertEqual(encode('X')['root_target'],IGNORE)
        self.assertEqual(encode('N')['root_target'],12)
        self.assertEqual(encode('nonsense')['status'],'unsupported')

    def test_jazz_aliases(self):
        for raw in ['AbM7','G-7','A-7b5','C#o7','C-(M7)','Bb7#5(b9)','C6/9','G7sus4','C5']:
            self.assertNotEqual(encode(raw,'jazzsamba')['status'],'unsupported',raw)
        self.assertEqual(encode('C-(M7)','jazzsamba')['quality_target'],QUALITIES.index('minmaj7'))

    def test_silence_only_trim(self):
        events=[dict(start=0,end=8,raw_label='C:maj'),dict(start=8,end=12,raw_label='N')]
        c,issues,adjust=clean_intervals(events,10,'harte')
        self.assertFalse(issues);self.assertEqual(c[-1]['end'],10);self.assertEqual(c[-1]['source_end'],12)
        self.assertEqual(adjust[-1]['reason'],'terminal_no_chord_trim')
        events[-1]['raw_label']='G:maj'
        self.assertTrue(clean_intervals(events,10,'harte')[1])
        self.assertTrue(clean_intervals([dict(start=0,end=4,raw_label='C'),dict(start=3,end=5,raw_label='G')],6,'harte')[1])

    def test_group_split(self):
        rows=[dict(dataset='GuitarSet',group_id=f'GuitarSet:progression:{i}',audio_sha256=f'{i}-{j}') for i in (1,2,3) for j in range(4)]
        assign_splits(rows)
        self.assertEqual({r['split'] for r in rows},{'train','val','test'})
        for group in {r['group_id'] for r in rows}:
            self.assertEqual(len({r['split'] for r in rows if r['group_id']==group}),1)
        copy=[dict(r) for r in reversed(rows)];assign_splits(copy)
        self.assertEqual({r['group_id']:r['split'] for r in rows},{r['group_id']:r['split'] for r in copy})

try:
    import torch
    HAS_TORCH=True
except ImportError:HAS_TORCH=False

@unittest.skipUnless(HAS_TORCH,'PyTorch required for loader/training integration')
class LoaderTrainingTests(unittest.TestCase):
    def test_masks(self):
        from training.data import targets
        root,quality=targets([dict(start=.2,end=.5,root_target=0,quality_target=0),dict(start=.5,end=.7,root_target=12,quality_target=IGNORE)],np.array([0,.2,.4,.5,.7]))
        self.assertEqual(root.tolist(),[IGNORE,0,0,12,IGNORE]);self.assertEqual(quality.tolist(),[IGNORE,0,0,IGNORE,IGNORE])

    def test_real_training_resume_and_hash_guard(self):
        import shutil
        from training.train import train
        from training.data import UnifiedFrames
        ffmpeg=shutil.which('ffmpeg')
        if not ffmpeg:
            import os
            ffmpeg=os.getenv('FFMPEG_BIN')
        if not ffmpeg:self.skipTest('FFmpeg required')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'unified';data.mkdir()
            for split,freq in [('train',261.6),('val',293.6)]:
                audio=root/(split+'.wav');t=np.arange(24000)/24000;sf.write(audio,np.sin(2*np.pi*freq*t)*.1,24000)
                row=dict(schema_version=SCHEMA,vocabulary_version=encode('C')['vocabulary_version'],training_ready=True,issues=[],dataset='fixture',recording_id=split,group_id=split,style='fixture',split=split,audio=audio.name,audio_sha256=digest(audio),duration=1,intervals=[dict(start=0,end=1,**encode('C:maj'))])
                (data/(split+'.jsonl')).write_text(json.dumps(row)+'\n')
            # A nonexistent test audio proves that the training path does not open test data.
            (data/'test.jsonl').write_text('{"audio":"does-not-exist"}\n')
            (data/'metadata.json').write_text(json.dumps(dict(data_root=str(root))))
            args=argparse.Namespace(data=data,data_root=None,output=root/'run',cache=root/'cache',ffmpeg=ffmpeg,device='cpu',epochs=2,batch_size=4,lr=.001,context=1,seed=17,patience=5,max_recordings_per_dataset=0,max_chunks_per_record=1,resume=False)
            with redirect_stdout(io.StringIO()):result=train(args)
            self.assertEqual(result['epochs_completed'],2);self.assertFalse(result['test_evaluated'])
            args.resume=True;args.epochs=3
            with redirect_stdout(io.StringIO()):result=train(args)
            self.assertEqual(result['epochs_completed'],3)
            args.lr=.002
            with self.assertRaisesRegex(ValueError,'fingerprint'):
                with redirect_stdout(io.StringIO()):train(args)
            sf.write(root/'train.wav',np.zeros(24000),24000)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):UnifiedFrames(data/'train.jsonl',root,root/'cache',ffmpeg)

if __name__=='__main__':unittest.main()
