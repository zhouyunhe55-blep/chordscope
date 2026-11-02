import importlib,io,wave,time
import httpx
from fastapi.testclient import TestClient

def wav():
 b=io.BytesIO()
 with wave.open(b,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b'\0\0'*24000)
 return b.getvalue()

def test_upload_analyze_export_restart(tmp_path,monkeypatch):
 monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
 from app import main
 importlib.reload(main)
 real=httpx.AsyncClient
 def handler(request):
  if request.url.path=='/health':return httpx.Response(200,json={})
  return httpx.Response(200,json={'text':'[0s] C5\n[0.5s] Dm7b5'})
 monkeypatch.setattr(main.httpx,'AsyncClient',lambda **kw:real(transport=httpx.MockTransport(handler),**kw))
 with TestClient(main.app) as c:
  assert c.post('/api/assets',files={'file':('bad.wav',b'bad')}).status_code==422
  a=c.post('/api/assets',files={'file':('test.wav',wav())});assert a.status_code==201
  asset=a.json()['id']
  assert c.get('/api/assets/'+asset+'/audio',headers={'Range':'bytes=0-99'}).status_code==206
  t=c.post('/api/analyses',json={'asset_id':asset,'style':'jazz'});assert t.status_code==202
  id=t.json()['id']
  for _ in range(100):
   status=c.get('/api/analyses/'+id).json()['status']
   if status in ('succeeded','failed'):break
   time.sleep(.01)
  assert status=='succeeded'
  assert c.get('/api/analyses/'+id+'/result').json()['chords'][1]['label']=='D:hdim7'
  assert 'C:5' in c.get('/api/analyses/'+id+'/export?format=lab').text
  assert c.get('/api/analyses/'+id+'/export?format=csv').status_code==200
  evidence=c.get('/api/assets/'+asset+'/chroma').json()
  assert len(evidence['pitch_classes'])==12 and len(evidence['chroma'][0])==12
  original=c.get('/api/analyses/'+id+'/result').json()
  revision={'parent_version_id':None,'reviewed':True,'chords':[{'start':0,'end':1,'label':'C/E'}]}
  saved=c.post('/api/analyses/'+id+'/versions',json=revision)
  assert saved.status_code==201
  vid=saved.json()['version_id']
  assert saved.json()['quality_status']=='reviewed'
  assert c.get('/api/analyses/'+id+'/result').json()==original
  assert 'C:maj/E' in c.get('/api/analyses/'+id+'/export?format=lab&version_id='+vid).text
  assert c.post('/api/analyses/'+id+'/versions',json=revision).status_code==409
  revision['parent_version_id']=vid
  revision['chords'][0]['start']=.1
  assert c.post('/api/analyses/'+id+'/versions',json=revision).status_code==422
  assert len(c.get('/api/analyses/'+id+'/versions').json())==1
  main.app.state.busy=True
  assert c.post('/api/analyses',json={'asset_id':asset}).status_code==409
 with TestClient(main.app) as c:
  assert c.get('/api/analyses').json()[0]['id']==id
  assert c.get('/api/analyses/'+id+'/result').status_code==200
