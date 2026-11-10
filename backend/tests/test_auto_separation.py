import importlib
import time
from fastapi.testclient import TestClient
from test_api import wav


def test_auto_separation_hands_off_gpu_slot(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path));monkeypatch.setenv('ANALYSIS_ENGINE','lightweight')
    from app import main
    importlib.reload(main)
    async def probe():return {'ready':True,'artifact_dir':'fixture'}
    async def infer(*args):return {'engine':'lightweight','duration':1,'chords':[{'start':0,'end':1,'label':'C:maj'}]}
    async def separate(body):
        assert not main.app.state.busy
        main.app.state.busy=True
        return {'id':'separation-fixture','status':'pending'}
    monkeypatch.setattr(main.lightweight,'probe',probe);monkeypatch.setattr(main.lightweight,'infer',infer)
    with TestClient(main.app) as c:
        monkeypatch.setattr(main.app.state,'start_separation',separate)
        asset=c.post('/api/assets',files={'file':('test.wav',wav())}).json()
        task=c.post('/api/analyses',json={'asset_id':asset['id'],'separate_tracks':True}).json()
        for _ in range(100):
            status=c.get('/api/analyses/'+task['id']).json()
            if status['status']=='succeeded':break
            time.sleep(.01)
        result=c.get('/api/analyses/'+task['id']+'/result').json()
        assert result['separation_job_id']=='separation-fixture'
        assert main.app.state.busy
