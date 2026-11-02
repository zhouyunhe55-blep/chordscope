import json,time,requests
from pathlib import Path
root=Path('/root/autodl-tmp/chordscope')
prompts=[('native-cn','请转录这段音乐的和弦，包含每个和弦的起止时间和名称。'),('json-example-en','Transcribe the chords in this 20-second audio. Return a JSON object only. Each segment MUST include all three fields: start, end, label. Use a chord name like C, Am, F, G7, or N for no chord. Schema example (format only, not the answer): {"chords":[{"start":0.0,"end":2.0,"label":"C"}]}. Include every chord label, even when the same chord repeats. Use X when uncertain. Do not omit labels.')]
for name,prompt in prompts:
 start=time.perf_counter()
 r=requests.post('http://127.0.0.1:30000/generate',json={'text':prompt,'audio_data':str(root/'samples/tonghua-20s.wav'),'sampling_params':{'max_new_tokens':1024,'temperature':0.0}},timeout=600)
 data={'prompt':prompt,'elapsed_seconds':time.perf_counter()-start,'response':r.json()}
 (root/f'reports/probe-{name}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
 print(name,json.dumps(data,ensure_ascii=False),flush=True)
