from pathlib import Path
import json, numpy as np, soundfile as sf
root=Path('/root/autodl-tmp/chordscope/samples')
sr=24000
segments=[]
parts=[]
for i,(label,notes) in enumerate([('C:maj',[48,52,55]),('A:min',[45,48,52]),('F:maj',[41,45,48]),('G:maj',[43,47,50])]):
    t=np.arange(sr*2)/sr
    y=np.zeros_like(t)
    for note in notes:
        freq=440*2**((note-69)/12)
        for harmonic in range(1,5):
            y+=np.sin(2*np.pi*freq*harmonic*t)/harmonic
    envelope=np.minimum(t/0.025,1)*np.minimum((2-t)/0.05,1)
    parts.append(0.75*y/np.max(np.abs(y))*envelope)
    segments.append({'start':i*2.0,'end':(i+1)*2.0,'label':label})
sf.write(root/'synthetic-C-Am-F-G.wav',np.concatenate(parts),sr)
(root/'synthetic-C-Am-F-G.reference.json').write_text(json.dumps({'synthetic':True,'chords':segments},indent=2))
