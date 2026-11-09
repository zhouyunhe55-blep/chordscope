import importlib
import io
import time
import wave

from fastapi.testclient import TestClient
import soundfile as sf


def audio(seconds):
    b=io.BytesIO()
    with wave.open(b,'wb') as w:
        w.setparams((1,2,24000,0,'NONE','not compressed'))
        w.writeframes(b'\0\0'*round(seconds*24000))
    return b.getvalue()


def test_full_song_upload_visualization_export_and_moss_guard(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    monkeypatch.setenv('ANALYSIS_ENGINE','lightweight')
    from app import main
    importlib.reload(main)
    async def ready():return dict(ready=True,artifact_dir='/fixture')
    async def infer(path,artifact):
        d=sf.info(path).duration
        return dict(engine='lightweight',duration=d,quality_status='needs_review',raw_text='fixture',chords=[dict(start=0,end=d,label='C:maj')])
    monkeypatch.setattr(main.lightweight,'probe',ready)
    monkeypatch.setattr(main.lightweight,'infer',infer)
    with TestClient(main.app) as c:
        health=c.get('/api/health').json()
        assert health['max_audio_seconds']==1200 and health['max_upload_mb']==200
        uploaded=c.post('/api/assets',files={'file':('full.wav',audio(65.35))})
        assert uploaded.status_code==201
        asset=uploaded.json();assert asset['duration']==65.35
        wave_data=c.get('/api/assets/'+asset['id']+'/waveform').json()
        assert len(wave_data['peaks'])==240 and wave_data['duration']==65.35
        chroma=c.get('/api/assets/'+asset['id']+'/chroma').json()
        assert chroma['duration']==65.35 and chroma['total_frames']==654
        assert chroma['display_frames']==600 and len(chroma['chroma'])==600
        rejected=c.post('/api/analyses',json=dict(asset_id=asset['id'],engine='moss'))
        assert rejected.status_code==422 and not main.app.state.busy
        task=c.post('/api/analyses',json=dict(asset_id=asset['id'])).json()
        for _ in range(100):
            status=c.get('/api/analyses/'+task['id']).json()
            if status['status'] in ('succeeded','failed'):break
            time.sleep(.01)
        assert status['status']=='succeeded'
        result=c.get('/api/analyses/'+task['id']+'/result').json()
        assert result['duration']==65.35 and result['chords'][-1]['end']==65.35
        assert '65.350' in c.get('/api/analyses/'+task['id']+'/export?format=lab').text


def test_over_duration_and_size_reject_without_truncation_or_orphans(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    monkeypatch.setattr(main,'MAX_SECONDS',2)
    monkeypatch.setattr(main,'MAX_UPLOAD_MB',1)
    with TestClient(main.app) as c:
        response=c.post('/api/assets',files={'file':('too-long.wav',audio(3))})
        assert response.status_code==422 and response.json()['detail']=='audio_too_long'
        assert c.post('/api/assets',files={'file':('too-large.wav',b'x'*(1024*1024+1))}).status_code==413
        assert not list(tmp_path.glob('*.wav')) and not list(tmp_path.glob('*.upload'))
