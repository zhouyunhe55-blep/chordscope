"""Prepare 24 unlabelled, playable review tasks; never manufacture human labels."""
import html
import json
from pathlib import Path
from training.robustness.native import ROOT
from training.robustness.paired_data import OUT
from training.robustness.next_data import save,sha


def main():
    source=ROOT/'runs/robustness/large-live-v1'
    manifest=json.loads((source/'manifest.json').read_text())
    target=OUT/'manual-review';target.mkdir(exist_ok=True)
    tasks=[]
    for row in manifest['cases']:
        for index in range(4):
            tasks.append(dict(id=row['id']+f'-{index:02d}',song=row['title'],recording=row['id'],
                source_url=row['source_url'],chart_url=row['chart_url'],audio_sha256=row['audio_sha256'],
                audio='../../large-live-v1/'+row['audio'],offset_seconds=index*30,duration=30.,
                status='pending',reviewer='',segments=[]))
    payload=dict(tasks=tasks,reference_type='unlabelled review tasks; NOT ground truth',
        selection='24 consecutive 30-second excerpts from six historical 120-second development clips',
        limitations=['only three songs and four concerts, not 24 independent songs',
            'recordings already used for weak-reference development',
            'performance correctness and chord labels require human verification'],
        source_manifest_sha256=sha(source/'manifest.json'))
    save(target/'tasks.json',payload)
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>现场和弦人工复核</title>
<style>body{max-width:1000px;margin:40px auto;padding:20px;font:16px system-ui;background:#eee;color:#111}article{background:white;padding:22px;margin:18px 0;border:1px solid #999}h1,h2{font-weight:800}textarea{width:96%;height:130px;font:15px monospace}button,input{padding:9px;margin:8px}audio{width:100%}.note{color:#555}</style>
<h1>现场和弦人工复核 · 待标注</h1><p>24 个片段来自 3 首歌、4 场演出，属于已使用过的开发素材，不能作为新的盲测集。这里没有预填模型预测或代理标签。</p>
<p>听录音，参考曲谱，填写实际演奏和弦。时间以片段起点为 0 秒，格式：起点,终点,Harte 和弦，例如 0,3.5,D:maj。不确定写 X，无和弦写 N。覆盖完整 30 秒，不留空隙。曲谱仅作参考，不能直接当作现场答案。</p>
<label>复核人<input id="reviewer" placeholder="姓名或稳定编号"></label><button id="export">导出复核记录</button><p id="message"></p><main></main>
<script>const payload=__DATA__;const states=[];
for(const t of payload.tasks){const a=document.createElement('article');const h=document.createElement('h2');h.textContent=t.song+' · '+t.offset_seconds+'–'+(t.offset_seconds+30)+'s';a.append(h);
const link=document.createElement('a');link.href=t.chart_url;link.textContent='参考曲谱';link.target='_blank';a.append(link);
const audio=document.createElement('audio');audio.controls=true;audio.preload='none';audio.src=t.audio;a.append(audio);
const play=document.createElement('button');play.textContent='播放这个片段';play.onclick=()=>{audio.currentTime=t.offset_seconds;audio.play()};a.append(play);
audio.ontimeupdate=()=>{if(audio.currentTime>=t.offset_seconds+30)audio.pause()};
const text=document.createElement('textarea');text.placeholder='0,30,X';a.append(text);
const comment=document.createElement('input');comment.placeholder='疑点、错音或参考依据';a.append(comment);
const done=document.createElement('input');done.type='checkbox';const label=document.createElement('label');label.append(done,document.createTextNode('我已听辨并完成这一片段'));a.append(label);
document.querySelector('main').append(a);states.push({t,text,comment,done})}
document.querySelector('#export').onclick=()=>{try{const reviewer=document.querySelector('#reviewer').value.trim();const tasks=states.map(({t,text,comment,done})=>{
const segments=text.value.trim()?text.value.trim().split(/\\n/).map(line=>{const parts=line.split(',');return{start:Number(parts[0]),end:Number(parts[1]),label:parts.slice(2).join(',').trim()}}):[];
if(done.checked){if(!reviewer)throw Error('请填写复核人');let cursor=0;for(const s of segments){if(!Number.isFinite(s.start)||!Number.isFinite(s.end)||Math.abs(s.start-cursor)>.001||s.end<=s.start||!s.label)throw Error(t.id+'：时间有空隙或无效');cursor=s.end}if(Math.abs(cursor-30)>.001)throw Error(t.id+'：需要覆盖完整 30 秒')}
return{...t,segments,status:done.checked?'reviewed':'pending',reviewer:done.checked?reviewer:'',notes:comment.value}});
const blob=new Blob([JSON.stringify({...payload,tasks,exported_at:new Date().toISOString(),independently_verified_gold:false},null,2)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='concert-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);document.querySelector('#message').textContent='已导出。人工复核记录仍需独立审查，不能自动视作金标准。'}catch(e){document.querySelector('#message').textContent=e.message}};
</script></html>'''.replace('__DATA__',data)
    (target/'review.html').write_text(page,encoding='utf-8')
    print(target/'review.html')


if __name__=='__main__':main()
