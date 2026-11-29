"""On-demand full-song lead sheets, serialized with existing GPU jobs."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from fastapi import HTTPException
from fastapi.responses import FileResponse

ROOT=Path(__file__).resolve().parents[2]


def register(app):
    jobs={}

    def resolve(asset_id):
        from . import main as m
        asset=m.row('assets',asset_id)
        # Lead-sheet harmony is inferred from the original mix, also when reviewing stems.
        with m.db() as c:
            entry=c.execute("SELECT result FROM analyses WHERE asset_id=? AND status='succeeded' ORDER BY created DESC LIMIT 1",(asset_id,)).fetchone()
        parent=json.loads(entry['result']).get('parent_asset_id') if entry else None
        if parent:asset=m.row('assets',parent)
        return m,asset,m.DATA/'lead-sheets'/asset['id']

    def status(m,asset,folder):
        result=folder/'result.json'
        if result.is_file():return dict(status='succeeded',asset_id=asset['id'],result=json.loads(result.read_text(encoding='utf-8')))
        return jobs.get(asset['id'],dict(status='not_started',asset_id=asset['id']))

    async def run(m,asset,folder):
        process=None
        try:
            jobs[asset['id']]=dict(status='running',asset_id=asset['id'])
            python=Path(os.getenv('SHEETSAGE2_PYTHON',str(ROOT/'.envs/sheetsage2'/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))))
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/'worker.log').open('wb') as log:
                process=await asyncio.create_subprocess_exec(str(python),'-m','training.lead_sheet',
                    '--audio',asset['path'],'--output',str(folder),cwd=ROOT,stdout=log,stderr=log)
                await asyncio.wait_for(process.wait(),max(600,asset['duration']*8))
            if process.returncode or not (folder/'result.json').is_file():
                raise RuntimeError('SheetSage2 could not produce a lead sheet. Please retry; see worker.log for details.')
            jobs.pop(asset['id'],None)
        except asyncio.CancelledError:
            jobs[asset['id']]=dict(status='interrupted',asset_id=asset['id'],error='Transcription interrupted. Generate again to retry.')
            raise
        except Exception as exc:
            jobs[asset['id']]=dict(status='failed',asset_id=asset['id'],error=str(exc) or 'Transcription timed out. Please retry.')
        finally:
            if process is not None and process.returncode is None:process.kill();await process.wait()
            app.state.busy=False

    @app.get('/api/assets/{asset_id}/lead-sheet')
    async def get(asset_id:str):
        return status(*resolve(asset_id))

    @app.post('/api/assets/{asset_id}/lead-sheet',status_code=202)
    async def create(asset_id:str):
        m,asset,folder=resolve(asset_id);current=status(m,asset,folder)
        if current['status'] in ('succeeded','running'):return current
        python=Path(os.getenv('SHEETSAGE2_PYTHON',str(ROOT/'.envs/sheetsage2'/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))))
        if not python.is_file() or not (ROOT/'cache/sheetsage2/manifest.json').is_file():raise HTTPException(503,'SheetSage2 is not installed. Run scripts/setup_sheetsage2.ps1 first.')
        if app.state.busy:raise HTTPException(409,'Another audio task is using the GPU. Try again when it finishes.')
        app.state.busy=True
        task=asyncio.create_task(run(m,asset,folder));app.state.tasks.add(task);task.add_done_callback(app.state.tasks.discard)
        jobs[asset['id']]=dict(status='running',asset_id=asset['id'])
        return jobs[asset['id']]

    @app.get('/api/assets/{asset_id}/lead-sheet/export/{format}')
    async def export(asset_id:str,format:str):
        if format not in ('abc','mid','json'):raise HTTPException(404,'Unknown lead-sheet format')
        m,asset,folder=resolve(asset_id)
        filename={'abc':'vocal.abc','mid':'transcription.mid','json':'result.json'}[format]
        path=folder/filename
        if not (folder/'result.json').is_file() or not path.is_file():raise HTTPException(404,'Generate a lead sheet first')
        return FileResponse(path,filename='ChordScope-lead-sheet.'+format,
            media_type={'abc':'text/vnd.abc','mid':'audio/midi','json':'application/json'}[format])
