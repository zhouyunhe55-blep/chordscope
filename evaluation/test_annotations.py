import json
from pathlib import Path
import tempfile
import unittest
from process_annotations import canonical, convert, crop, balanced, process

class AnnotationTests(unittest.TestCase):
    def test_loss_aware_conversion(self):
        for raw,expected in [('AbM7','Ab:maj7'),('G-7','G:min7'),('A-7b5','A:hdim7'),('C#o7','C#:dim7'),('Bo','B:dim'),('BbMaj','Bb:maj'),('Bb7#5(b9)','Bb:7#5b9'),('N.C.','N'),('C5','C:5'),('C/E','C:maj/E')]:
            self.assertEqual(canonical(raw),expected,raw)
        for raw in ['C6/9','C-(M7)','Bb9sus4','Db#5','invalid']:
            self.assertIsNone(canonical(raw),raw)

    def test_timing_and_crop(self):
        events=[dict(start=1,end=4,raw_label='C7'),dict(start=4,end=5,raw_label='F7')]
        chords,issues=convert(events,6)
        self.assertEqual(issues,[])
        clipped=crop(chords,2,4.5)
        self.assertEqual([(x['start'],x['end']) for x in clipped],[(0,2),(2,2.5)])
        self.assertEqual(clipped[0]['source_row'],1)
        self.assertEqual(sum(x['end']-x['start'] for x in crop(chords,0,6)),4)
        _,issues=convert([dict(start=0,end=0,raw_label='C'),dict(start=2,end=4,raw_label='C'),dict(start=1,end=2,raw_label='G')],5)
        self.assertEqual(len(issues),2)

    def test_balanced_excludes_held_out_and_quarantine(self):
        rows=[]
        for style in ('rock','jazz'):
            for work in ('a','b'):
                for start in (0,30):rows.append(dict(dataset=style,style=style,work_id=work,recording_id=work,start=start,split='train',review_status='not_reviewed'))
        rows.append(dict(rows[0],split='test',work_id='held-out'))
        rows.append(dict(rows[0],review_status='timing_review_required',work_id='bad'))
        selected=balanced(rows,3)
        self.assertEqual(len(selected),6)
        self.assertEqual({r['work_id'] for r in selected},{'a','b'})

    def test_pipeline_and_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'manifests').mkdir()
            (root/'source.json').write_text(json.dumps([dict(start=1,end=5,raw_label='CM7')]))
            record=dict(dataset='JazzSAMBA-sync',recording_id='r',work_id='w',split='train',duration=6,annotation='source.json',audio='a.flac',audio_sha256='hash',style='jazz')
            clip=dict(record,start=0,end=6)
            (root/'manifests/recordings.jsonl').write_text(json.dumps(record)+'\n')
            (root/'manifests/clips.jsonl').write_text(json.dumps(clip)+'\n')
            with self.assertRaisesRegex(ValueError,'overwrite'):
                process(root,root/'manifests')
            result=process(root,root/'out')
            self.assertEqual(result['mapped_seconds'],4)
            output=json.loads(next((root/'out/clips').glob('*.json')).read_text())
            self.assertEqual(output['unannotated_seconds'],2)
            self.assertFalse(output['eligible_for_formal_evaluation'])
            self.assertEqual(output['review_status'],'not_reviewed')
            duplicate=dict(record,recording_id='other',split='test')
            (root/'manifests/recordings.jsonl').write_text(json.dumps(record)+'\n'+json.dumps(duplicate)+'\n')
            with self.assertRaisesRegex(ValueError,'leaks'):process(root,root/'other')

if __name__=='__main__':unittest.main()
