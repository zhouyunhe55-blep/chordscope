"""Jazz symbol supervision: unstated extensions/bass remain unknown."""
import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from functools import lru_cache
import numpy as np
from .native import ROOT,SIZES,vendor_context

SOURCE=ROOT/'datasets/robustness'
OUT=ROOT/'runs/robustness/jazz-adaptation-v1'


def tune_id(title):
    s=unicodedata.normalize('NFKD',title).encode('ascii','ignore').decode().lower()
    s=re.sub(r'[^a-z0-9]+',' ',s).strip()
    s=re.sub(r'^(the|a|an) ','',s)
    return s


def split(title):
    value=int(hashlib.sha256(('jazz-split-20261129:'+tune_id(title)).encode()).hexdigest()[:8],16)%100
    return 'train' if value<70 else 'val' if value<85 else 'test'


@lru_cache(maxsize=4096)
def targets(label):
    strict=np.full(6,-100,np.int64);partial=np.full(6,-100,np.int64)
    if label=='N':return dict(root=0,quality=0,strict=[0]*6,partial=[0]*6,label=label)
    match=re.match(r'^([A-G][#b]?)(?::([^/]+))?(?:/(.+))?$',label)
    if not match:return dict(root=-100,quality=-100,strict=strict.tolist(),partial=partial.tolist(),label=label)
    letter,body,bass=match.groups();body=body or 'maj';canonical=letter+':'+body+('/'+bass if bass else '')
    with vendor_context():
        from complex_chord import Chord
        try:a=Chord(canonical).to_numpy().astype(np.int64)
        except Exception:return dict(root=-100,quality=-100,strict=strict.tolist(),partial=partial.tolist(),label=canonical)
    pc=({'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[letter[0]]+(1 if '#' in letter else -1 if 'b' in letter else 0))%12
    quality=(int(a[0])-1)//12+1 if a[0]>0 and a[0]<SIZES[0] else -100
    encoded=np.array([a[0],a[1]+1,*a[2:]],np.int64)
    for k,size in enumerate(SIZES):
        if 0<=encoded[k]<size:strict[k]=encoded[k]
    partial[0]=strict[0]
    if bass:partial[1]=strict[1]  # Walking bass is not automatically the named root.
    partial[2:]=np.where(strict[2:]>0,strict[2:],-100)
    # Named 11/13 do not establish every implied lower extension as audible.
    quality_name=body.split('(')[0]
    mods=body[len(quality_name):]
    if quality_name in ('11','min11','13','min13'):
        if not re.search(r'(?<!\d)[#b]?9(?!\d)',mods):partial[3]=-100
    if quality_name in ('13','min13') and not re.search(r'(?<!\d)[#b]?11(?!\d)',mods):partial[4]=-100
    return dict(root=int(pc)+1,quality=quality,strict=strict.tolist(),partial=partial.tolist(),label=canonical)


def jaah_rows():
    root=SOURCE/'jaah';z=zipfile.ZipFile(root/'labs.zip');result=[]
    for name in sorted(n for n in z.namelist() if n.endswith('.lab') and not n.startswith('__MACOSX/')):
        identifier=name.rsplit('/',1)[-1][:-4];metadata=json.loads((root/'annotations'/(identifier+'.json')).read_text(encoding='utf-8-sig'))
        intervals=[]
        for line in z.read(name).decode().splitlines():
            a,b,label=line.split(maxsplit=2);a=float(a);b=float(b)
            if b>a:intervals.append(dict(start=a,end=b,label=label.strip()))
        result.append(dict(dataset='JAAH',id=identifier,title=metadata['title'],artist=metadata['artist'],
            tune=tune_id(metadata['title']),split=split(metadata['title']),duration=float(metadata['duration']),
            mbid=metadata.get('mbid'),intervals=intervals,
            features=str(root/'features'/(identifier+'.csv.gz'))))
    return result


def jsir_rows():
    root=SOURCE/'jsir';result=[]
    for row in json.loads((root/'metadata.json').read_text(encoding='utf-8-sig')):
        path=root/row['files']['chords'];segments=root/row['files']['segments']
        if not path.exists() or not segments.exists():continue
        events=list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        valid=list(csv.DictReader(io.StringIO(segments.read_text(encoding='utf-8-sig'))));intervals=[]
        for i,e in enumerate(events):
            start=float(e['time']);end=float(events[i+1]['time']) if i+1<len(events) else float(row['audio_length'])
            for region in valid:
                a=max(start,float(region['start']));b=min(end,float(region['end']))
                if b>a:intervals.append(dict(start=a,end=b,label=e['chord']))
        result.append(dict(dataset='JSIR',id=row['yt_id'],title=row['standard'],artist=row['artist'],
            tune=tune_id(row['standard']),split=split(row['standard']),duration=float(row['audio_length']),
            musicbrainz_id=row.get('musicbrainz_id'),intervals=intervals,features=None,
            audio_expected=str(root/row['files']['audio'])))
    return result
