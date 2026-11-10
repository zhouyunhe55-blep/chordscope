import asyncio
import importlib
import json
import os
from pathlib import Path
import signal
import shlex
import sqlite3
import sys
import time
import pytest
from fastapi.testclient import TestClient
from test_api import wav


def setup_main(tmp_path,monkeypatch,default='lightweight'):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path));monkeypatch.setenv('ANALYSIS_ENGINE',default)
    from app import main
    importlib.reload(main)
    return main


def test_lightweight_unavailable_releases_slot(tmp_path,monkeypatch):
    main=setup_main(tmp_path,monkeypatch)
    async def unavailable():return dict(ready=False)
    monkeypatch.setattr(main.lightweight,'probe',unavailable)
    with TestClient(main.app) as client:
        asset=client.post('/api/assets',files={'file':('a.wav',wav())}).json()['id']
        assert client.post('/api/analyses',json=dict(asset_id=asset)).status_code==503
        assert not main.app.state.busy
        assert client.post('/api/analyses',json=dict(asset_id=asset,engine='invalid')).status_code==422


def test_lightweight_result_revision_and_export(tmp_path,monkeypatch):
    main=setup_main(tmp_path,monkeypatch)
    async def ready():return dict(ready=True,model_id='fixture',artifact_dir='/fixture')
    async def infer(audio,artifact):
        assert artifact=='/fixture'
        return dict(schema_version='1.0',engine='lightweight',duration=1,model_id='fixture',checkpoint_sha256='fixture',quality_status='needs_review',warnings=['bass_and_extensions_not_predicted'],raw_text='[0s] C:minmaj7',chords=[dict(start=0,end=1,label='C:minmaj7',raw_label='C:minmaj7',parse_status='supported',needs_review=True)])
    monkeypatch.setattr(main.lightweight,'probe',ready);monkeypatch.setattr(main.lightweight,'infer',infer)
    with TestClient(main.app) as c:
        health=c.get('/api/health').json();assert health['model']=='ready' and health['engine']=='lightweight'
        assert 'artifact_dir' not in health['engines']['lightweight']
        asset=c.post('/api/assets',files={'file':('a.wav',wav())}).json()['id']
        task=c.post('/api/analyses',json=dict(asset_id=asset));assert task.status_code==202
        id=task.json()['id']
        for _ in range(100):
            if c.get('/api/analyses/'+id).json()['status']=='succeeded':break
            time.sleep(.01)
        result=c.get('/api/analyses/'+id+'/result').json()
        assert result['model_id']=='fixture' and result['engine']=='lightweight'
        assert c.get('/api/analyses').json()[0]['engine']=='lightweight'
        saved=c.post('/api/analyses/'+id+'/versions',json=dict(reviewed=True,chords=[dict(start=0,end=1,label='C:minmaj7')]))
        assert saved.status_code==201
        for fmt in ('json','csv','lab'):
            assert c.get('/api/analyses/'+id+'/export?format='+fmt).status_code==200
        assert c.get('/api/analyses/'+id+'/result').json()==result


def test_legacy_database_migrates(tmp_path,monkeypatch):
    main=setup_main(tmp_path,monkeypatch,default='moss')
    with sqlite3.connect(tmp_path/'chordscope.sqlite') as db:
        db.execute('CREATE TABLE analyses(id TEXT PRIMARY KEY,asset_id TEXT,style TEXT,status TEXT,error TEXT,result TEXT,created REAL)')
        db.execute("INSERT INTO analyses VALUES('old','asset','rock','failed',NULL,NULL,0)")
    with TestClient(main.app):
        with sqlite3.connect(tmp_path/'chordscope.sqlite') as db:
            assert db.execute("SELECT engine FROM analyses WHERE id='old'").fetchone()[0]=='moss'


def test_local_worker_timeout_is_killed(tmp_path,monkeypatch):
    from app import lightweight
    marker=tmp_path/'pid'
    executable=tmp_path/'fake_worker.py'
    executable.write_text('import os,time\nfrom pathlib import Path\nPath('+repr(str(marker))+').write_text(str(os.getpid()))\ntime.sleep(30)\n')
    monkeypatch.setattr(lightweight,'settings',lambda:(None,sys.executable))
    real_spawn=asyncio.create_subprocess_exec
    spawned=[]
    async def spawn_started(*args,**kwargs):
        process=await real_spawn(sys.executable,str(executable),**kwargs)
        spawned.append(process)
        for _ in range(250):
            if marker.exists():return process
            await asyncio.sleep(.02)
        process.kill();await process.wait()
        raise AssertionError('Fixture worker did not start')
    monkeypatch.setattr(lightweight.asyncio,'create_subprocess_exec',spawn_started)
    with pytest.raises(TimeoutError):asyncio.run(lightweight.worker([],timeout=.1))
    assert spawned[0].returncode is not None
