#!/usr/bin/env python3
"""Call local MOSS, preserve raw output, and validate parsed intervals."""
import argparse,json,time
from pathlib import Path
import requests,soundfile as sf
from chord_parser import parse_native,parse_json
p=argparse.ArgumentParser()
p.add_argument('audio',type=Path)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--url',default='http://127.0.0.1:30000')
p.add_argument('--max-tokens',type=int,default=1024)
p.add_argument('--format',choices=['native','json'],default='native')
a=p.parse_args(); audio=a.audio.resolve(strict=True); duration=sf.info(str(audio)).duration
prompt='请转录这段音乐的和弦，包含每个和弦的起止时间和名称。'
if a.format=='json':
    prompt=(f'分析这段 {duration:.3f} 秒音频的和弦变化。只输出 JSON 对象，包含 chords 数组。'
            '每项包含 start、end、label；时间单位为秒。使用 C:maj、A:min、G:7 等标签。'
            '无和弦用 N，无法判断用 X。区间按时间排序，start < end，覆盖全片段。')
start=time.perf_counter()
r=requests.post(a.url.rstrip('/')+'/generate',json={'text':prompt,'audio_data':str(audio),
    'sampling_params':{'max_new_tokens':a.max_tokens,'temperature':0.0}},timeout=600)
r.raise_for_status(); response=r.json(); raw=response.get('text','')
result={'schema_version':'0.2','audio':{'path':str(audio),'duration':duration},'prompt':prompt,
        'prompt_version':'native-onset-v1' if a.format=='native' else 'json-v1',
        'elapsed_seconds':time.perf_counter()-start,'response':response,'parse_status':'failed',
        'analysis_status':'failed','chords':None,'warnings':[],'validation_error':None}
try:
    result['chords'],result['warnings']=(parse_native if a.format=='native' else parse_json)(raw,duration)
    result['parse_status']='valid'
    result['analysis_status']='partial' if any(c['label']=='X' for c in result['chords']) else 'needs_review'
except (ValueError,KeyError,TypeError) as e: result['validation_error']=str(e)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({'output':str(a.output),'elapsed_seconds':result['elapsed_seconds'],
 'parse_status':result['parse_status'],'analysis_status':result['analysis_status'],'text':raw},ensure_ascii=False,indent=2))
raise SystemExit(0 if result['parse_status']=='valid' else 2)
