"""Rebuild a cached score after chord edits, without running the audio model."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import types
from training.lead_sheet import select_voice


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    package=types.ModuleType('score_rebuild');package.__path__=[str(Path(__file__).resolve().parents[1]/'cache/sheetsage2/model')];sys.modules['score_rebuild']=package
    notation=importlib.import_module('score_rebuild.notation_sheetsage2')
    midi=importlib.import_module('score_rebuild.midi_sheetsage2')
    original=json.loads((a.folder/'result.json').read_text(encoding='utf-8'))
    edits=json.loads(a.input.read_text(encoding='utf-8'))
    native=a.folder/'native/notation'
    def rows(name):
        return [line.split() for line in (native/name).read_text(encoding='utf-8').splitlines() if line.strip()]
    beats=[[float(t),int(i),int(n),int(d)] for t,i,n,d in rows('song_beats.txt')]
    keys=[[float(t),float(e),v] for t,e,v in rows('song_keys.txt')]
    structures=[[float(t),float(e),v] for t,e,v in rows('song_structures.txt')]
    chords=[[c['start'],c['end'],c['label']] for c in edits]
    melody=(native/'song_melody.mid').read_bytes()
    abc,score=notation.generate_abc_from_data(melody,beats,chords,keys,structures)
    playback,midis=midi.build_playback(melody,chords,score,original['duration'])
    text=''.join(f'{t}\t{e}\t{v}\n' for t,e,v in chords)
    result=dict(original,abc=abc,vocal_abc=select_voice(abc,'Vocal'),instrumental_abc=select_voice(abc,'Ins'),
        labs={**original['labs'],'chord':text},playback=playback,edited_chords=True)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'result.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
    (a.output/'vocal.abc').write_text(result['vocal_abc'],encoding='utf-8')
    (a.output/'transcription.mid').write_bytes(midis['transcription'])


if __name__=='__main__':main()
