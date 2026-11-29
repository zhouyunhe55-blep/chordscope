"""Local low-volume listening samples and an explicitly unverified user prediction."""
import json
from pathlib import Path
from training.robustness.complex_catalog import OUT
from training.robustness.complex_data import DATA


def main():
    rows=[r for r in json.loads((DATA/'manifest.json').read_text()) if r['index']==108]
    user=json.loads((OUT/'user-audio.json').read_text())
    payload=json.dumps(dict(rows=rows,user=user,audio=Path('C:/Users/hhhhh/Downloads/monume-song-2-576958.mp3').as_uri()),ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>复杂和弦研究样本</title>
<style>body{max-width:1050px;margin:35px auto;padding:20px;font:16px system-ui;background:#eee;color:#111}h1,h2,h3{font-weight:800}article{background:white;padding:20px;margin:15px 0;border:1px solid #aaa}audio{width:100%}button,select{padding:8px;margin:5px}p{line-height:1.7}.labels{display:flex;flex-wrap:wrap;max-height:280px;overflow:auto}.labels button{font-size:12px}</style>
<h1>复杂和弦研究样本 · 未替换网页模型</h1><p>这是单一音色库渲染的受控样本，非真实演奏和现场录音。名称来自程序编配，候选只覆盖预声明的 21 类目录，不能当作穷尽所有音乐解释。音量默认 30%。</p>
<h2>用户音频 · 第一预设种子的实验输出，未人工确认</h2><section id="user"></section><h2>21 类完整音和弦试听</h2><section id="samples"></section>
<script>const d=__DATA__;let current=null;
function audio(src){const a=document.createElement('audio');a.controls=true;a.preload='none';a.src=src;a.volume=.3;a.onplay=()=>{if(current&&current!==a)current.pause();current=a};return a}
const u=document.querySelector('#user');const ua=audio(d.audio);u.append(ua);const labels=document.createElement('div');labels.className='labels';for(const c of d.user.chords){const b=document.createElement('button');b.textContent=c.start.toFixed(1)+'s '+c.label;b.onclick=()=>{ua.currentTime=c.start;ua.play()};labels.append(b)}u.append(labels);
for(const r of d.rows){const card=document.createElement('article');const h=document.createElement('h3');h.textContent=r.events[0].intended;card.append(h);const p=document.createElement('p');p.textContent='同音高集合候选：'+r.events[0].candidates.join('、');card.append(p);const select=document.createElement('select');for(const value of ['clean','changed']){const o=document.createElement('option');o.value=value;o.textContent=value==='clean'?'原音色':r.changed_view;select.append(o)}const a=audio('data/'+r.id+'-clean.wav');select.onchange=()=>{a.pause();a.src='data/'+r.id+'-'+select.value+'.wav'};card.append(select,a);document.querySelector('#samples').append(card)}
</script></html>'''.replace('__DATA__',payload)
    (OUT/'review.html').write_text(page,encoding='utf-8');print(OUT/'review.html')


if __name__=='__main__':main()
