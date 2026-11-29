"""Seal expanded data QA, quantify active supervision, and smoke-test the loader."""
from collections import Counter
import json
import hashlib
import mido
import numpy as np
from training.robustness.band100 import SOURCE,OUT
from training.robustness.band100_loader import BandWindows
from training.robustness.native import SIZES
from training.robustness.next_data import save,sha
from scripts.download_band100 import INDEX_URL,INDEX_MD5


def main():
    rows=json.loads((OUT/'manifest.json').read_text());summary=json.loads((OUT/'summary.json').read_text())
    if sha(OUT/'manifest.json')!=summary['manifest_sha256']:raise ValueError('Manifest changed')
    index_bytes=(SOURCE/'mirdata-index.json').read_bytes()
    if hashlib.md5(index_bytes).hexdigest()!=INDEX_MD5:raise ValueError('Independent index checksum changed')
    source_index=json.loads(index_bytes)
    original_checksums={v[0]:v[1] for section in ['tracks','multitracks'] for r in source_index[section].values()
        for v in r.values() if isinstance(v,list) and len(v)==2 and isinstance(v[0],str) and v[0].startswith('slakh2100_flac_redux/')}
    independent_verified=0
    distributions=Counter();split_totals={s:Counter() for s in ['train','val','test']};timing_warnings=[]
    for row in rows:
        path=OUT/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Cache changed')
        source=SOURCE/'subset'/('validation' if row['split']=='val' else row['split'])/row['id']
        for entry in row['identity']['source_files']:
            if sha(source/entry)!=row['identity']['source_files'][entry]:raise ValueError('Source changed')
            original='slakh2100_flac_redux/'+str(source.relative_to(SOURCE/'subset')).replace('\\','/')+'/'+entry
            if original not in original_checksums:raise ValueError('File missing from independent source index')
            if hashlib.md5((source/entry).read_bytes()).hexdigest()!=original_checksums[original]:
                raise ValueError('Mirror differs from independent source index: '+original)
            independent_verified+=1
            if not entry.endswith('.mid'):continue
            midi=mido.MidiFile(str(source/entry))
            if midi.type not in (0,1):raise ValueError('Unexpected asynchronous MIDI type')
            extra=[e.type for track in midi.tracks[1:] for e in track if e.type in ('set_tempo','time_signature','key_signature')]
            if extra:
                timing_warnings.append(dict(recording=row['id'],file=entry,events=dict(Counter(extra))))
                if entry.startswith('MIDI/') and 'set_tempo' in extra:
                    raise ValueError('Rendered-stem tempo requires repair before supervision')
        with np.load(path) as z:
            expected={'cqt','chord_targets','pitch_targets','bass_targets','pitch_known','chord_known','frame_weights'}
            if set(z.files)!=expected:raise ValueError('Cache schema differs')
            n=row['frames'];weights=z['frame_weights'];known=z['pitch_known'];active=z['pitch_targets'].any(1)
            if z['cqt'].shape!=(n,252) or z['pitch_targets'].shape!=(n,12) or z['chord_targets'].shape!=(n,6):raise ValueError('Unaligned features')
            if not np.isfinite(z['cqt']).all() or not np.isfinite(weights).all():raise ValueError('Nonfinite features')
            if not np.all((z['pitch_targets']==0)|(z['pitch_targets']==1)):raise ValueError('Invalid pitch labels')
            if abs(float(weights.sum())-row['duration'])>.002:raise ValueError('Duration weights lost audio')
            for k,size in enumerate(SIZES):
                labels=z['chord_targets'][:,k]
                if not np.all((labels==-100)|((labels>=0)&(labels<size))):raise ValueError('Invalid chord head targets')
            if not np.all((z['bass_targets']>=0)&(z['bass_targets']<=12)):raise ValueError('Invalid auxiliary bass labels')
            if not (known&active).any():raise ValueError('No active pitch training frames')
            values=dict(audio_seconds=float(weights.sum()),pitch_active_seconds=float(weights[known&active].sum()),
                pitch_silence_seconds=float(weights[known&~active].sum()),pitch_unknown_seconds=float(weights[~known].sum()),
                chord_seconds=float(weights[z['chord_known']].sum()),
                all_six_chord_heads_seconds=float(weights[(z['chord_targets']>=0).all(1)].sum()))
            split_totals[row['split']].update(values)
        for r in row['reference']:
            if r['label']!='X':distributions[r['label'].split(':',1)[1].split('/')[0]]+=r['end']-r['start']
    smoke=[]
    for split in ['train','val','test']:
        dataset=BandWindows(split=split,allow_test=split=='test')
        for index in [0,len(dataset)-1]:
            item=dataset[index]
            if item['cqt'].shape!=(320,252) or item['split']!=split:raise ValueError('Loader smoke failed')
            smoke.append(dict(split=split,recording=item['recording_id'],frames=320,
                pitch_valid_frames=int(item['pitch_known'].sum()),chord_valid_frames=int(item['chord_known'].sum())))
    save(OUT/'quality-audit.json',dict(compositions_verified=len(rows),all_downloaded_hashes_rechecked=True,
        independent_mirdata_index_url=INDEX_URL,independent_index_md5=INDEX_MD5,
        independent_original_file_md5_matches=independent_verified,independent_source_mismatches=0,
        all_cache_hashes_shapes_ranges_and_duration_weights_verified=True,
        per_split={s:dict(v) for s,v in split_totals.items()},strict_chord_quality_seconds=dict(distributions),
        source_midi_meta_warnings=timing_warnings,rendered_stem_nonzero_track_tempo_files=0,
        timing_note='source all_src warnings are recorded; labels use individually rendered stem MIDI; no per-track acoustic alignment measurement',
        loader_smoke=smoke,optimizer_steps=0,production_model_changed=False))
    print(json.dumps({s:dict(v) for s,v in split_totals.items()},indent=2),flush=True)


if __name__=='__main__':main()
