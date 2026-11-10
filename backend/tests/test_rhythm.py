import importlib
import json
import time
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from app.rhythm import estimate


def test_tempo_proposal_does_not_invent_meter(tmp_path):
    path=tmp_path/'pulse.wav';x=np.zeros(24000*12,dtype='float32')
    for t in np.arange(.2,12,.5):
        i=int(t*24000);x[i:i+400]=np.hanning(400)
    sf.write(path,x,24000)
    r=estimate(path)
    assert r['status']=='proposal' and abs(r['bpm']-120)<3
    assert 'numerator' not in r and 'first_downbeat' not in r
    sf.write(path,np.zeros(24000*5),24000)
    assert estimate(path)['status']=='unavailable'


def test_confirmed_grid_shared_with_stems(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        with main.db() as db:
            for aid in ('root','vocal'):
                db.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(aid,aid,20,'unused.wav',time.time()))
            db.execute('INSERT INTO analyses(id,asset_id,status,result,engine) VALUES(?,?,?,?,?)',('a','vocal','succeeded',json.dumps({'parent_asset_id':'root'}),'lightweight'))
        assert c.get('/api/assets/root/rhythm').json()['status']=='unconfirmed'
        body={'bpm':120,'numerator':3,'denominator':4,'first_downbeat':1.5}
        r=c.post('/api/assets/vocal/rhythm',json=body);assert r.status_code==200
        assert c.get('/api/assets/root/rhythm').json()==r.json()
        assert c.get('/api/assets/vocal/rhythm').json()==r.json()
        assert c.post('/api/assets/root/rhythm',json={**body,'first_downbeat':21}).status_code==422
        assert c.post('/api/assets/root/rhythm',json={**body,'denominator':3}).status_code==422
