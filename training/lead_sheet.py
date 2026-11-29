"""Full SheetSage2 transcription in the isolated, pinned CUDA environment."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from training.sheetsage2 import SheetSage2


def select_voice(abc, voice):
    """Keep an actual decoded melody, preserving its meter, key and chord symbols."""
    lines=[];in_body=False;selected=True
    for line in abc.splitlines():
        if line.startswith('V:'):
            name=line[2:].strip().split()[0]
            if 'clef=' in line:
                if name==voice:lines.append(line)
            else:
                in_body=True;selected=name==voice
                if selected:lines.append(line)
        elif not in_body or selected:
            if not line.startswith('%%score'):lines.append(line)
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--audio',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();adapter=SheetSage2(window=30.)
    import torch
    audio,sr=sf.read(a.audio,dtype='float32',always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():raise ValueError('Invalid audio')
    prompts=['timestamp','downbeat_meter','structure','key','chord_full','melody_full']
    with torch.inference_mode():
        result=adapter.model.transcribe(audio.T,sampling_rate=sr,prompts=prompts,dtype='bf16',
            overlap_seconds=5.,lookahead_seconds=2.,output_dir=a.output/'native')
    abc=result.get('abc')
    if not abc:raise ValueError('SheetSage2 could not construct a score: '+str(result.get('abc_error')))
    for voice,name in [('Vocal','vocal'),('Ins','instrumental')]:
        text=select_voice(abc,voice)
        # Native exports place chord symbols on Vocal only. Do not invent Ins chords.
        (a.output/(name+'.abc')).write_text(text,encoding='utf-8')
    (a.output/'full.abc').write_text(abc,encoding='utf-8')
    (a.output/'transcription.mid').write_bytes(result['midi'])
    notes=[]
    for event in result['events']:
        for note in event.get('values',{}).get('melody',[]):
            notes.append(dict(start=float(event['time']),end=float(note['end_time']),
                pitch=int(note['pitch']),track=int(note['track'])))
    payload=dict(engine='sheetsage2_ar',duration=len(audio)/sr,abc=abc,
        vocal_abc=select_voice(abc,'Vocal'),instrumental_abc=select_voice(abc,'Ins'),
        melody_notes=notes,labs=result['labs'],playback=result.get('playback'),
        elapsed_seconds=round(time.monotonic()-started,2),device=torch.cuda.get_device_name(),
        quality_status='prediction_needs_review',
        inference=dict(window_seconds=30,overlap_seconds=5,lookahead_seconds=2,prompts=prompts,
            official_paper_protocol=False),
        notice='Model-transcribed melody, rhythm and chords; review required. CC BY-NC 4.0 weights.')
    tmp=a.output/'result.tmp';tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    tmp.replace(a.output/'result.json')
    print(json.dumps(dict(duration=payload['duration'],notes=len(notes),elapsed=payload['elapsed_seconds'])),flush=True)


if __name__=='__main__':main()
