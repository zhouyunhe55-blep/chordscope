import importlib
import json
import time
from pathlib import Path
from fastapi.testclient import TestClient
from test_api import wav


def test_stereo_upload_and_missing_legacy_source(tmp_path,monkeypatch):
    import soundfile as sf
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        asset=c.post('/api/assets',files={'file':('a.wav',wav())}).json()
        source=tmp_path/(asset['id']+'.source.wav')
        assert sf.info(source).channels==2
        source.unlink()
        assert c.post('/api/separations',json={'asset_id':asset['id']}).status_code==422


def test_job_cancel_releases_gpu_slot(tmp_path,monkeypatch):
    import asyncio
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main,stems
    importlib.reload(main)
    async def ready():return {'ready':True,'device':'cuda','artifact_dir':'fixture'}
    monkeypatch.setattr(main.lightweight,'probe',ready)
    class FakeProcess:
        returncode=None
        def kill(self):self.returncode=-1
        async def wait(self):return self.returncode
        async def communicate(self):await asyncio.sleep(60)
    async def spawn(*a,**k):return FakeProcess()
    monkeypatch.setattr(stems.asyncio,'create_subprocess_exec',spawn)
    # Upload before replacing the subprocess API used by FFmpeg.
    with TestClient(main.app) as c:
        aid='fixture';(tmp_path/(aid+'.source.wav')).write_bytes(wav())
        with main.db() as db:db.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(aid,'test',1,str(tmp_path/'test.wav'),time.time()))
        job=c.post('/api/separations',json={'asset_id':aid});assert job.status_code==202
        assert c.post('/api/separations',json={'asset_id':aid}).status_code==409
        cancelled=c.post('/api/separations/'+job.json()['id']+'/cancel')
        assert cancelled.json()['status']=='cancelled'
        assert not main.app.state.busy
        assert c.get('/api/separations/'+job.json()['id']+'/audio/vocals').status_code==409
