"""Persistent separation jobs; the shared busy slot serializes GPU work."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from . import lightweight, chordformer


class SeparationInput(BaseModel):
    asset_id:str


def register(app):
    # Resolve lazily so importing the API during test reloads remains safe.
    def api():
        from . import main
        return main

    def update(id,**fields):
        with api().db() as c:
            c.execute('UPDATE separations SET '+','.join(k+'=?' for k in fields)+' WHERE id=?',(*fields.values(),id))

    async def run(id,asset,source,artifact):
        m=api();process=None;folder=m.DATA/'stems'/id
        try:
            update(id,status='running')
            env=os.environ.copy();env['ANALYSIS_ENGINE']=m.DEFAULT_ENGINE;env.setdefault('TORCH_HOME',str(lightweight.ROOT/'cache/torch'))
            process=await asyncio.create_subprocess_exec(sys.executable,'-m','training.separate','--source',str(source),'--output',str(folder),'--artifact',str(artifact),cwd=lightweight.ROOT,env=env,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            stdout,stderr=await asyncio.wait_for(process.communicate(),max(600,asset['duration']*15))
            if process.returncode:raise RuntimeError(stderr.decode(errors='replace')[-1500:])
            result=json.loads(stdout)
            with m.db() as c:
                for name,track in result['tracks'].items():
                    aid=uuid.uuid4().hex;rid=uuid.uuid4().hex;r=track['result']
                    r.update(analysis_id=rid,asset_id=aid,parent_asset_id=asset['id'])
                    c.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(aid,name+' · '+asset['name'],r['duration'],track['analysis_audio'],time.time()))
                    c.execute('INSERT INTO analyses(id,asset_id,style,status,error,result,created,engine) VALUES(?,?,?,?,?,?,?,?)',(rid,aid,'unknown','succeeded',None,json.dumps(r),time.time(),r.get('engine','chordformer')))
                    track.update(asset_id=aid,analysis_id=rid,audio_url=f'/api/separations/{id}/audio/{name}')
                    track.pop('analysis_audio');track.pop('audio')
                c.execute("UPDATE separations SET status='succeeded',result=? WHERE id=?",(json.dumps(result),id))
        except asyncio.CancelledError:
            update(id,status='cancelled',error='cancelled');raise
        except Exception as exc:
            update(id,status='failed',error=str(exc)[-1500:])
        finally:
            if process is not None and process.returncode is None:
                process.kill();await process.wait()
            if m.row('separations',id)['status']!='succeeded' and folder.exists():shutil.rmtree(folder)
            app.state.busy=False
            app.state.separation_tasks.pop(id,None)

    @app.post('/api/separations',status_code=202)
    async def create(body:SeparationInput):
        m=api();asset=m.row('assets',body.asset_id)
        source=m.DATA/(asset['id']+'.source.wav')
        if not source.is_file():raise HTTPException(422,'original_stereo_missing_upload_again')
        if app.state.busy:raise HTTPException(409,'analysis_busy')
        app.state.busy=True
        try:
            adapter=chordformer if m.DEFAULT_ENGINE=='chordformer' else lightweight
            ready=await adapter.probe()
            if not ready.get('ready') or ready.get('device')!='cuda':raise HTTPException(503,'cuda_model_unavailable')
            id=uuid.uuid4().hex
            with m.db() as c:c.execute('INSERT INTO separations VALUES(?,?,?,?,?,?)',(id,asset['id'],'pending',None,None,time.time()))
            task=asyncio.create_task(run(id,asset,source,ready['artifact_dir']))
            app.state.separation_tasks[id]=task;app.state.tasks.add(task);task.add_done_callback(app.state.tasks.discard)
            return dict(id=id,status='pending')
        except BaseException:
            app.state.busy=False;raise

    app.state.start_separation=create

    @app.get('/api/assets/{asset_id}/separations')
    def history(asset_id:str):
        m=api();m.row('assets',asset_id)
        with m.db() as c:return [dict(r) for r in c.execute('SELECT id,status,error,created FROM separations WHERE asset_id=? ORDER BY created DESC',(asset_id,))]

    @app.get('/api/separations/{id}')
    def status(id:str):
        r=api().row('separations',id);r['result']=json.loads(r['result']) if r['result'] else None
        return r

    @app.post('/api/separations/{id}/cancel')
    async def cancel(id:str):
        r=api().row('separations',id)
        task=app.state.separation_tasks.get(id)
        if task:
            task.cancel();await asyncio.gather(task,return_exceptions=True)
            if api().row('separations',id)['status']=='pending':
                update(id,status='cancelled',error='cancelled')
                app.state.busy=False
                app.state.separation_tasks.pop(id,None)
        return status(id)

    @app.get('/api/separations/{id}/audio/{track}')
    def audio(id:str,track:str,download:bool=False):
        r=api().row('separations',id)
        if track not in ('vocals','instrumental'):raise HTTPException(404,'track_not_found')
        if r['status']!='succeeded':raise HTTPException(409,'result_not_ready')
        return FileResponse(api().DATA/'stems'/id/(track+'.wav'),media_type='audio/wav',filename=(track+'.wav') if download else None)
