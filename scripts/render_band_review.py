"""Local listening workbench; provisional MIDI labels are explicitly marked."""
import json
from training.robustness.native import ROOT
from training.robustness.next_data import save


def main():
    diagnostic=ROOT/'runs/robustness/band-diagnostic-v1'
    pilot=ROOT/'runs/robustness/band-pilot-v1'
    report=json.loads((diagnostic/'report.json').read_text());protocol=json.loads((diagnostic/'protocol.json').read_text())
    rows=json.loads((pilot/'manifest.json').read_text())
    payload=dict(files=protocol['files'],conditions=protocol['conditions'],pilot=rows)
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>干扰诊断与混音标签复核</title>
<style>body{margin:40px auto;max-width:1100px;padding:20px;font:16px system-ui;color:#111;background:#eee}h1,h2,h3{font-weight:800}article{padding:20px;margin:18px 0;background:white;border:1px solid #aaa}audio{width:100%;margin:10px 0}button,select{padding:9px;margin:5px}.timeline{display:flex;flex-wrap:wrap;gap:5px}.timeline button{font-size:12px}p{line-height:1.7}</style>
<h1>干扰诊断与完整混音候选标签</h1><p>这里是开发实验，不是盲测。鼓轨来自采样合成；失真、房间和白噪声为模拟条件。所有音频均只在本机读取。候选和弦由 MIDI 严格推导，未人工确认；灰色未知段不能计作识别成功。</p>
<h2>同一演奏的干扰对比</h2><section id="diagnostic"></section><h2>六首混音的候选标签 · 待人工听辨</h2><section id="pilot"></section>
<script>const data=__DATA__;let active=null;
function player(src){const audio=document.createElement('audio');audio.controls=true;audio.preload='none';audio.src=src;audio.volume=.35;audio.onplay=()=>{if(active&&active!==audio)active.pause();active=audio};return audio}
for(const name of data.files){const article=document.createElement('article');const title=document.createElement('h3');title.textContent=name;article.append(title);const select=document.createElement('select');for(const c of data.conditions){const option=document.createElement('option');option.value=c;option.textContent=c;select.append(option)}const audio=player('audio/'+name+'--clean.wav');select.onchange=()=>{const t=audio.currentTime;const playing=!audio.paused;audio.src='audio/'+name+'--'+select.value+'.wav';audio.onloadedmetadata=()=>{audio.currentTime=Math.min(t,audio.duration);if(playing)audio.play()}};article.append(select,audio);document.querySelector('#diagnostic').append(article)}
for(const row of data.pilot){const article=document.createElement('article');const title=document.createElement('h3');title.textContent=row.id+' · '+row.split+' · 候选覆盖 '+(100*row.coverage).toFixed(1)+'%';article.append(title);const audio=player('../band-pilot-v1/'+row.audio);article.append(audio);const timeline=document.createElement('div');timeline.className='timeline';for(const r of row.reference){if(r.label==='X')continue;const b=document.createElement('button');b.textContent=r.start.toFixed(2)+'–'+r.end.toFixed(2)+' '+r.label;b.onclick=()=>{audio.currentTime=Math.max(0,r.start-.5);audio.play()};timeline.append(b)}article.append(timeline);document.querySelector('#pilot').append(article)}
</script></html>'''.replace('__DATA__',data)
    (diagnostic/'review.html').write_text(page,encoding='utf-8')
    print(diagnostic/'review.html')


if __name__=='__main__':main()
