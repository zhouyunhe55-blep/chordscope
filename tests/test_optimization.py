import argparse
from contextlib import redirect_stdout
import io,json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import soundfile as sf
from training.models import RootRelativeMLP,root_relative,transpose_features,make_model
from training.optimize import sample_weights,collect_metrics,train,evaluate_run
from training.diagnostics import js_divergence,audit
from training.adapters import digest,SCHEMA
from training.expand_data import recover_zero_spans,recover_terminal_no_chord,expand
from training.vocabulary import encode,VERSION

class OptimizationTests(unittest.TestCase):
    def test_relative_pitch_invariance_and_masks(self):
        torch.manual_seed(1)
        x=torch.rand(4,120);roots=torch.tensor([0,2,7,12]);shifts=torch.tensor([4,7,1,5])
        moved,newroots=transpose_features(x,roots,shifts)
        self.assertEqual(newroots.tolist(),[4,9,8,12])
        self.assertTrue(torch.allclose(root_relative(x,roots)[:3],root_relative(moved,newroots)[:3]))
        model=RootRelativeMLP(120,32,0).eval()
        with torch.no_grad():
            _,q=model(x,roots);_,qt=model(moved,newroots)
        self.assertTrue(torch.allclose(q[:3],qt[:3],atol=1e-6))
        self.assertEqual(transpose_features(x,torch.tensor([-100,0,1,12]),shifts)[1][0].item(),-100)

    def test_equal_source_and_record_sampling(self):
        class Fixture:pass
        f=Fixture();f.records=[dict(dataset='a',style='rock'),dict(dataset='a',style='rock'),dict(dataset='b',style='jazz')]
        f.source=torch.tensor([0]*10+[1]*2+[2]*4)
        w=sample_weights(f)
        self.assertAlmostEqual(float(w[:12].sum()),float(w[12:].sum()))
        self.assertAlmostEqual(float(w[:10].sum()),float(w[10:12].sum()))

    def test_zero_span_recovery_is_training_only(self):
        row=dict(dataset='JazzSAMBA',split='train',duration=3,intervals=[dict(start=0,end=3)],issues=[dict(reason='invalid_or_overlapping_time',start=2,end=2)])
        self.assertTrue(recover_zero_spans(row)['training_ready'])
        self.assertIsNone(recover_zero_spans(dict(row,split='val')))
        self.assertIsNone(recover_zero_spans(dict(row,issues=[dict(reason='invalid_or_overlapping_time',start=1,end=2)])))

    def test_terminal_no_chord_recovery_never_clips_chords(self):
        row=dict(dataset='RWC-Pop',split='train',duration=10,intervals=[dict(start=0,end=8,raw_label='C:maj'),dict(start=8,end=20,raw_label='N')],issues=[dict(reason='non_silence_or_large_overrun')])
        result=recover_terminal_no_chord(row)
        self.assertEqual(result['intervals'][0],row['intervals'][0])
        self.assertEqual(result['intervals'][-1]['end'],10)
        self.assertEqual(row['intervals'][-1]['end'],20)
        self.assertIsNone(recover_terminal_no_chord(dict(row,split='val')))
        row['intervals'][-1]['raw_label']='G:maj'
        self.assertIsNone(recover_terminal_no_chord(row))

    def test_expansion_preserves_held_out_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'unified';data.mkdir()
            row=dict(dataset='JazzSAMBA',recording_id='train/preferred',group_id='train',split='train',duration=3,audio='a.wav',audio_sha256='train-sha',training_ready=False,issues=[dict(reason='invalid_or_overlapping_time',start=2,end=2)],intervals=[dict(start=0,end=3)])
            (data/'train.jsonl').write_text('')
            for split in ('val','test'):
                (data/(split+'.jsonl')).write_text(json.dumps(dict(dataset='JazzSAMBA',group_id=split,recording_id=split,split=split,training_ready=True,audio_sha256=split+'-sha',intervals='NOT USED FOR TRAINING'))+'\n')
            (data/'quarantine.json').write_text(json.dumps([row]));(data/'metadata.json').write_text(json.dumps(dict(data_root=str(root))))
            result=expand(data,root/'expanded',False)
            self.assertEqual(result['train_recordings'],1)
            for split in ('val','test'):self.assertEqual((data/(split+'.jsonl')).read_bytes(),(root/'expanded'/(split+'.jsonl')).read_bytes())

    def test_distribution_metric(self):
        self.assertAlmostEqual(js_divergence({'a':1},{'a':3}),0)
        self.assertAlmostEqual(js_divergence({'a':1},{'b':1}),1)

    def test_macro_metrics_not_dominated_by_long_records(self):
        class Fixture:pass
        f=Fixture();f.records=[dict(dataset='a',style='rock',recording_id='long'),dict(dataset='b',style='jazz',recording_id='short')]
        y=np.zeros(10,dtype=int);q=y.copy();rp=np.zeros(10,dtype=int);qp=np.array([0]*9+[1]);src=np.array([0]*9+[1]);loss=np.ones(10)
        result=collect_metrics(f,[(y,q,rp,qp,loss,loss,src)])
        self.assertEqual(result['joint_accuracy'],.9)
        self.assertEqual(result['target_style_macro_joint'],.5)
        self.assertEqual(len(result['family_confusion']),15)

    def test_optimization_cpu_train_and_resume(self):
        import os,shutil
        ffmpeg=os.getenv('FFMPEG_BIN') or shutil.which('ffmpeg')
        if not ffmpeg:self.skipTest('FFmpeg required')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'unified';data.mkdir()
            for split,freq in [('train',261.63),('val',293.66)]:
                audio=root/(split+'.wav');sf.write(audio,.1*np.sin(2*np.pi*freq*np.arange(24000)/24000),24000)
                row=dict(schema_version=SCHEMA,vocabulary_version=VERSION,training_ready=True,issues=[],adjustments=[],source_reference={},dataset='fixture',recording_id=split,group_id=split,style='rock',split=split,audio=audio.name,audio_sha256=digest(audio),duration=1,intervals=[dict(start=0,end=.25,**encode('N')),dict(start=.25,end=1,**encode('C:maj'))])
                (data/(split+'.jsonl')).write_text(json.dumps(row)+'\n')
            (data/'metadata.json').write_text(json.dumps(dict(data_root=str(root))))
            (data/'test.jsonl').write_text('not even parsed as JSON')
            report=audit(data,root/'audit.json',True);self.assertFalse(report['test_labels_read'])
            self.assertEqual(report['splits']['train']['sources']['fixture|rock']['masked_family_reasons']['no_chord'],.25)
            a=argparse.Namespace(data=data,data_root=None,output=root/'optimized',cache=root/'cache',ffmpeg=ffmpeg,device='cpu',epochs=2,patience=5,batch_size=4,lr=.001,context=2,seed=17,
                                 architecture='root-relative-mlp-v2',sampling='group-record',class_balance='sqrt',augment_transpose=True,label_smoothing=.02,max_recordings_per_dataset=0,max_chunks_per_record=1,resume=False)
            with redirect_stdout(io.StringIO()):result=train(a)
            self.assertEqual(result['epochs_completed'],2)
            a.resume=True;a.epochs=3
            with redirect_stdout(io.StringIO()):result=train(a)
            self.assertEqual(result['epochs_completed'],3)
            self.assertFalse(result['test_evaluated'])
            original=(a.output/'best.pt').read_bytes()
            a.resume=False
            with self.assertRaises(ValueError):train(a)
            self.assertEqual((a.output/'best.pt').read_bytes(),original)
            a.reference_run=a.output;a.output=root/'comparison.json'
            result=evaluate_run(a);self.assertIn('target_style_macro_joint',result)

if __name__=='__main__':unittest.main()
