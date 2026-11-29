"""Single-process analysis API. Run with --workers 1, bound to loopback."""
import asyncio, contextlib, json, os, sqlite3, subprocess, uuid, time, csv, io
from pathlib import Path
from contextlib import asynccontextmanager, contextmanager
from typing import Literal
import httpx, soundfile as sf
from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .chords import parse, validate, normalize
from .acoustic import features
from . import lightweight, chordformer
from .limits import MAX_AUDIO_SECONDS as MAX_SECONDS, MAX_UPLOAD_MB

DATA=Path(os.getenv('CHORDSCOPE_DATA','/root/autodl-tmp/chordscope/data')).resolve()
MOSS=os.getenv('MOSS_URL','http://127.0.0.1:30000')
PROMPT='请转录这段音乐的和弦，包含每个和弦的起止时间和名称。'
DEFAULT_ENGINE=os.getenv('ANALYSIS_ENGINE','moss')

@contextmanager
def db():
    c=sqlite3.connect(DATA/'chordscope.sqlite'); c.row_factory=sqlite3.Row
    try:
        with c: yield c
    finally: c.close()

def row(table,id):
    with db() as c: r=c.execute(f'SELECT * FROM {table} WHERE id=?',(id,)).fetchone()
    if r is None: raise HTTPException(404,'not_found')
    return dict(r)

def update(id,**fields):
    with db() as c: c.execute('UPDATE analyses SET '+','.join(k+'=?' for k in fields)+' WHERE id=?',(*fields.values(),id))

@asynccontextmanager
async def lifespan(app):
    if DEFAULT_ENGINE not in ('moss','lightweight','chordformer'):raise ValueError('Invalid ANALYSIS_ENGINE')
    DATA.mkdir(parents=True,exist_ok=True)
    with db() as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY,name TEXT,duration REAL,path TEXT,created REAL);
        CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY,asset_id TEXT,style TEXT,status TEXT,error TEXT,result TEXT,created REAL);
        CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,analysis_id TEXT,parent_id TEXT,result TEXT,created REAL);
        CREATE TABLE IF NOT EXISTS separations(id TEXT PRIMARY KEY,asset_id TEXT,status TEXT,error TEXT,result TEXT,created REAL);''')
        if 'engine' not in {r[1] for r in c.execute('PRAGMA table_info(analyses)')}:
            c.execute("ALTER TABLE analyses ADD COLUMN engine TEXT NOT NULL DEFAULT 'moss'")
        c.execute("UPDATE analyses SET status='interrupted',error='api_restarted' WHERE status IN ('pending','running','preprocessing','postprocessing')")
    with db() as c:c.execute("UPDATE separations SET status='interrupted',error='api_restarted' WHERE status IN ('pending','running')")
    app.state.busy=False; app.state.tasks=set();app.state.separation_tasks={}
    yield
    for task in app.state.tasks: task.cancel()
    await asyncio.gather(*app.state.tasks,return_exceptions=True)

app=FastAPI(title='ChordScope',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:3000','http://127.0.0.1:3000'],allow_methods=['GET','POST'],allow_headers=['Content-Type'])

@app.get('/api/health')
async def health():
    ready=False
    try:
        async with httpx.AsyncClient(timeout=3) as c: ready=(await c.get(MOSS+'/health')).is_success
    except httpx.HTTPError: pass
    light=await lightweight.probe() if DEFAULT_ENGINE!='chordformer' else dict(ready=False,reason='not_selected')
    former=await chordformer.probe() if DEFAULT_ENGINE=='chordformer' else dict(ready=False,reason='not_selected')
    engines=dict(moss=dict(ready=ready),lightweight={k:v for k,v in light.items() if k!='artifact_dir'},chordformer={k:v for k,v in former.items() if k!='artifact_dir'})
    return dict(api='ready',model='ready' if engines[DEFAULT_ENGINE]['ready'] else 'unavailable',engine=DEFAULT_ENGINE,engines=engines,busy=app.state.busy,max_audio_seconds=MAX_SECONDS if DEFAULT_ENGINE in ('lightweight','chordformer') else min(30,MAX_SECONDS),max_upload_mb=MAX_UPLOAD_MB)

@app.post('/api/assets',status_code=201)
async def upload(file:UploadFile):
    id=uuid.uuid4().hex; original=DATA/(id+'.upload'); audio=DATA/(id+'.wav'); size=0
    try:
        with original.open('wb') as out:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,'file_too_large')
                out.write(chunk)
        # Decode only the first limit+1 seconds to bound work on compressed uploads.
        proc=await asyncio.create_subprocess_exec(os.getenv('FFMPEG_BIN','/root/miniconda3/envs/moss-music/bin/ffmpeg'),'-v','error','-nostdin','-y','-i',str(original),'-t',str(MAX_SECONDS+1),'-vn','-ac','1','-ar','24000',str(audio),stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.PIPE)
        try: _,err=await asyncio.wait_for(proc.communicate(),max(30,min(300,MAX_SECONDS/4)))
        except (TimeoutError,asyncio.CancelledError) as exc:
            proc.kill(); await proc.wait()
            if isinstance(exc,asyncio.CancelledError):raise
            raise HTTPException(422,'decode_timeout')
        if proc.returncode: raise HTTPException(422,'invalid_audio')
        duration=sf.info(audio).duration
        if not 0<duration<=MAX_SECONDS: raise HTTPException(422,'audio_too_long')
        source=DATA/(id+'.source.wav')
        proc=await asyncio.create_subprocess_exec(os.getenv('FFMPEG_BIN','ffmpeg'),'-v','error','-nostdin','-y','-i',str(original),'-t',str(duration),'-vn','-ac','2','-ar','44100',str(source),stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.PIPE)
        try: _,err=await asyncio.wait_for(proc.communicate(),max(30,min(300,MAX_SECONDS/4)))
        except BaseException:
            if proc.returncode is None:proc.kill();await proc.wait()
            source.unlink(missing_ok=True);raise
        if proc.returncode:
            source.unlink(missing_ok=True);raise HTTPException(422,'source_decode_failed')
        with db() as c: c.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(id,Path(file.filename or 'audio').name,duration,str(audio),time.time()))
        return dict(id=id,name=file.filename,duration=duration,audio_url=f'/api/assets/{id}/audio')
    except BaseException:
        audio.unlink(missing_ok=True); (DATA/(id+'.source.wav')).unlink(missing_ok=True); raise
    finally:
        original.unlink(missing_ok=True); await file.close()

@app.get('/api/assets/{id}/waveform')
def waveform(id:str):
    import numpy as np
    with sf.SoundFile(row('assets',id)['path']) as audio:
        frames=len(audio);duration=frames/audio.samplerate;peaks=[]
        for i in range(240):
            start=i*frames//240;end=(i+1)*frames//240
            audio.seek(start);part=audio.read(end-start,dtype='float32')
            peaks.append(float(np.max(np.abs(part))) if part.size else 0)
    return dict(peaks=peaks,duration=duration)

@app.get('/api/assets/{id}/chroma')
def chroma(id:str):
    x,t,d=features(row('assets',id)['path'])
    import numpy as np
    total=len(t)
    if total>600:
        bins=np.array_split(np.arange(total),600)
        x=np.asarray([x[index].mean(axis=0) for index in bins])
        t=np.asarray([t[index[0]] for index in bins])
    return dict(total_frames=total,display_frames=len(t),feature_version='fft-chroma-bass-v1',pitch_classes=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'],times=t.tolist(),chroma=x[:,:12].tolist(),duration=d,notice='Spectral pitch-class energy, not a chord ground truth.')

@app.get('/api/assets/{id}/audio')
def audio(id:str): return FileResponse(row('assets',id)['path'],media_type='audio/wav')

class AnalysisInput(BaseModel):
    asset_id:str
    style:Literal['rock','jazz','mixed','unknown']='unknown'
    engine:Literal['moss','lightweight','chordformer']|None=None
    separate_tracks:bool=False

async def run(id,asset,engine='moss',artifact_dir=None,separate_tracks=False):
    # A transport timeout leaves ownership uncertain. Keep busy until service restart.
    uncertain=False;handoff=False
    try:
        update(id,status='running')
        if engine in ('lightweight','chordformer'):
            adapter=chordformer if engine=='chordformer' else lightweight
            response=await adapter.infer(asset['path'],artifact_dir)
            (DATA/(id+'.raw.json')).write_text(json.dumps(response,ensure_ascii=False))
            update(id,status='postprocessing')
            if abs(response['duration']-asset['duration'])>1e-5:raise ValueError('lightweight_duration_mismatch')
            validate(response['chords'],asset['duration'])
            result=dict(response,analysis_id=id,asset_id=asset['id'])
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(600,connect=5)) as client:
                r=await client.post(MOSS+'/generate',json=dict(text=PROMPT,audio_data=asset['path'],sampling_params=dict(max_new_tokens=2048,temperature=0)))
                r.raise_for_status(); response=r.json()
            (DATA/(id+'.raw.json')).write_text(json.dumps(response,ensure_ascii=False))
            update(id,status='postprocessing')
            chords=parse(response.get('text',''),asset['duration'])
            result=dict(schema_version='1.0',analysis_id=id,asset_id=asset['id'],duration=asset['duration'],prompt_version='native-onset-v1',parser_version='rock-jazz-v1',quality_status='needs_review',warnings=['accuracy_not_evaluated','ends_derived'],engine='moss',chords=chords,raw_text=response.get('text',''))
        if separate_tracks:
            # Transfer the single GPU slot to the separation task before exposing success.
            app.state.busy=False
            try:
                job=await app.state.start_separation(SeparationInput(asset_id=asset['id']))
                result['separation_job_id']=job['id'];handoff=True
            except Exception as exc:
                result['separation_error']=str(getattr(exc,'detail',exc))[:500]
        update(id,status='succeeded',result=json.dumps(result,ensure_ascii=False))
    except asyncio.CancelledError:
        update(id,status='interrupted',error='api_stopped'); raise
    except (httpx.ReadTimeout,httpx.WriteError,httpx.ReadError) as e:
        uncertain=True; update(id,status='failed',error='model_request_uncertain_restart_required')
    except Exception as e:
        update(id,status='failed',error=type(e).__name__+': '+str(e)[:250])
    finally:
        if not uncertain and not handoff: app.state.busy=False

@app.post('/api/analyses',status_code=202)
async def create(body:AnalysisInput):
    asset=row('assets',body.asset_id)
    if app.state.busy: raise HTTPException(409,'analysis_busy')
    app.state.busy=True
    try:
        engine=body.engine or DEFAULT_ENGINE
        artifact_dir=None
        if engine=='moss' and asset['duration']>30:
            raise HTTPException(422,'moss_short_clip_only_use_lightweight')
        if engine in ('lightweight','chordformer'):
            adapter=chordformer if engine=='chordformer' else lightweight
            ready=await adapter.probe()
            if not ready['ready']:raise HTTPException(503,engine+'_model_unavailable')
            artifact_dir=ready['artifact_dir']
        id=uuid.uuid4().hex
        with db() as c: c.execute('INSERT INTO analyses(id,asset_id,style,status,error,result,created,engine) VALUES(?,?,?,?,?,?,?,?)',(id,body.asset_id,body.style,'pending',None,None,time.time(),engine))
        task=asyncio.create_task(run(id,asset,engine,artifact_dir,body.separate_tracks)); app.state.tasks.add(task); task.add_done_callback(app.state.tasks.discard)
        return dict(id=id,status='pending',engine=engine)
    except BaseException:
        app.state.busy=False; raise

@app.get('/api/analyses')
def history(limit:int=Query(30,ge=1,le=100),offset:int=Query(0,ge=0)):
    with db() as c:
        return [dict(r) for r in c.execute("""SELECT a.id,a.asset_id,a.style,a.engine,a.status,a.error,a.created,s.name,s.duration,
            COALESCE(p.id,s.id) AS root_asset_id, COALESCE(p.name,s.name) AS recording_name,
            COALESCE(p.created,s.created) AS recording_created,
            COALESCE(json_extract(CASE WHEN json_valid(a.result) THEN a.result ELSE '{}' END,'$.source_track'),'original') AS track
            FROM analyses a JOIN assets s ON a.asset_id=s.id
            LEFT JOIN assets p ON p.id=json_extract(CASE WHEN json_valid(a.result) THEN a.result ELSE '{}' END,'$.parent_asset_id')
            ORDER BY a.created DESC,a.id DESC LIMIT ? OFFSET ?""",(limit,offset))]

@app.get('/api/analyses/{id}')
def status(id:str):
    r=row('analyses',id); r.pop('result'); r['asset']=row('assets',r['asset_id']); r['asset'].pop('path'); return r

@app.get('/api/analyses/{id}/result')
def result(id:str,version_id:str|None=None):
    r=row('analyses',id)
    if r['status']!='succeeded': raise HTTPException(409,'result_not_ready')
    if version_id:
        v=row('versions',version_id)
        if v['analysis_id']!=id: raise HTTPException(404,'version_not_found')
        return json.loads(v['result'])
    return json.loads(r['result'])

class EditedChord(BaseModel):
    start:float
    end:float
    label:str

class RevisionInput(BaseModel):
    parent_version_id:str|None=None
    reviewed:bool=False
    chords:list[EditedChord]

@app.get('/api/analyses/{id}/versions')
def versions(id:str):
    row('analyses',id)
    with db() as c:
        return [dict(v) for v in c.execute('SELECT id,parent_id,created FROM versions WHERE analysis_id=? ORDER BY created',(id,))]

@app.post('/api/analyses/{id}/versions',status_code=201)
def save_revision(id:str,body:RevisionInput):
    original=result(id)
    edited=[]
    for item in body.chords:
        label=normalize(item.label)
        if label is None:raise HTTPException(422,'unsupported_chord_label: '+item.label)
        edited.append(dict(start=item.start,end=item.end,label=label,raw_label=item.label,parse_status='supported',source='human',end_source='human',needs_review=not body.reviewed))
    try: validate(edited,original['duration'])
    except ValueError as e:raise HTTPException(422,str(e))
    revision=dict(original,chords=edited,quality_status='reviewed' if body.reviewed else 'needs_review',source='human_revision',parent_version_id=body.parent_version_id)
    vid=uuid.uuid4().hex;revision['version_id']=vid
    with db() as c:
        c.execute('BEGIN IMMEDIATE')
        last=c.execute('SELECT id FROM versions WHERE analysis_id=? ORDER BY created DESC LIMIT 1',(id,)).fetchone()
        if (last['id'] if last else None)!=body.parent_version_id:raise HTTPException(409,'revision_conflict_reload_latest')
        c.execute('INSERT INTO versions VALUES(?,?,?,?,?)',(vid,id,body.parent_version_id,json.dumps(revision,ensure_ascii=False),time.time()))
    return revision

@app.get('/api/analyses/{id}/export')
def export(id:str,format:Literal['json','csv','lab']='json',version_id:str|None=None):
    r=result(id,version_id)
    if format=='json': content=json.dumps(r,ensure_ascii=False,indent=2); mime='application/json'
    elif format=='lab': content='\n'.join(f"{x['start']:.6f}\t{x['end']:.6f}\t{x['label']}" for x in r['chords']); mime='text/plain'
    else:
        out=io.StringIO(); w=csv.writer(out); w.writerow(['start','end','label','raw_label','parse_status'])
        for x in r['chords']: w.writerow([x[k] for k in ['start','end','label','raw_label','parse_status']])
        content=out.getvalue(); mime='text/csv'
    return Response(content,media_type=mime,headers={'Content-Disposition':f'attachment; filename="{id}.{format}"'})


from .stems import register, SeparationInput
register(app)

from .rhythm import register as register_rhythm
register_rhythm(app)

from .lead_sheet import register as register_lead_sheet
register_lead_sheet(app)
