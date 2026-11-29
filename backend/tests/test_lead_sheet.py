import importlib
import json
import time
from fastapi.testclient import TestClient


def test_cached_lead_sheet_shared_with_stems_and_exports(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as client:
        with main.db() as db:
            for aid in ('root','vocal'):
                db.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(aid,aid,152,'unused.wav',time.time()))
            db.execute('INSERT INTO analyses(id,asset_id,status,result,engine) VALUES(?,?,?,?,?)',
                ('a','vocal','succeeded',json.dumps({'parent_asset_id':'root'}),'chordformer'))
        assert client.get('/api/assets/root/lead-sheet').json()['status']=='not_started'
        folder=tmp_path/'lead-sheets/root';folder.mkdir(parents=True)
        payload={'engine':'sheetsage2_ar','duration':152,'abc':'X:1\nK:C\nC4|','melody_notes':[]}
        (folder/'result.json').write_text(json.dumps(payload),encoding='utf-8')
        (folder/'vocal.abc').write_text(payload['abc'],encoding='utf-8')
        (folder/'transcription.mid').write_bytes(b'MThd')
        for aid in ('root','vocal'):
            r=client.get('/api/assets/'+aid+'/lead-sheet').json()
            assert r['status']=='succeeded' and r['asset_id']=='root' and r['result']==payload
            assert client.post('/api/assets/'+aid+'/lead-sheet').json()==r
            assert client.get('/api/assets/'+aid+'/lead-sheet/export/abc').text.replace('\r\n','\n')==payload['abc']
            assert client.get('/api/assets/'+aid+'/lead-sheet/export/mid').content==b'MThd'
            assert client.get('/api/assets/'+aid+'/lead-sheet/export/json').json()==payload
        assert client.get('/api/assets/root/lead-sheet/export/wav').status_code==404
        assert client.get('/api/assets/missing/lead-sheet').status_code==404
        # Invalid edits must not change the existing score.
        r=client.post('/api/assets/root/lead-sheet/chords',json={'chords':[{'start':0,'end':152,'label':'invalid!'}]})
        assert r.status_code==422
        assert client.get('/api/assets/root/lead-sheet').json()['result']==payload
        edited=folder/'edited';edited.mkdir()
        revised={**payload,'edited_chords':True,'abc':'X:1\nK:C\nD4|'}
        (edited/'result.json').write_text(json.dumps(revised),encoding='utf-8')
        (edited/'vocal.abc').write_text(revised['abc'],encoding='utf-8')
        assert client.get('/api/assets/vocal/lead-sheet').json()['result']==revised
        assert client.get('/api/assets/root/lead-sheet/export/abc').text.replace('\r\n','\n')==revised['abc']


def test_busy_gpu_does_not_start_transcription(tmp_path,monkeypatch):
    import sys
    from app import lead_sheet
    monkeypatch.setattr(lead_sheet,'ROOT',tmp_path)
    monkeypatch.setenv('SHEETSAGE2_PYTHON',sys.executable)
    snapshot=tmp_path/'cache/sheetsage2';snapshot.mkdir(parents=True)
    (snapshot/'manifest.json').write_text('{}',encoding='utf-8')
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as client:
        with main.db() as db:db.execute('INSERT INTO assets VALUES(?,?,?,?,?)',('root','song',152,'unused.wav',time.time()))
        main.app.state.busy=True
        assert client.post('/api/assets/root/lead-sheet').status_code==409
        assert not main.app.state.tasks
        assert client.get('/api/assets/root/lead-sheet/export/json').status_code==404
