"""Build a local, playable comparison without redistributing concert audio."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
import mir_eval.chord
from evaluation.robustness.live_audit import OUTPUT, check_manifest, labels_at, save
from evaluation.robustness import live_audit as audit

NAMES={'chordformer':'ChordFormer · 5 folds','C0':'C0 · original fold 0',
       'C2':'C2 · tone adaptation','sheetsage2':'SheetSage2 · local configuration'}


def main():
    global OUTPUT,NAMES
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--directory',type=Path,default=OUTPUT)
    args=parser.parse_args();OUTPUT=args.directory.resolve();audit.OUTPUT=OUTPUT
    m=check_manifest(); report=json.loads((OUTPUT/'report.json').read_text(encoding='utf-8'))
    available={p.name for p in (OUTPUT/'predictions').iterdir() if p.is_dir()}
    if not set(NAMES).issubset(available):
        NAMES={p.name:p.name for p in sorted((OUTPUT/'predictions').iterdir()) if p.is_dir()}
    if 'fixed_tonic_controls' not in report:
        report['fixed_tonic_controls']=[]
        for row in m['cases']:
            proxy=json.loads((OUTPUT/row['proxy']).read_text())
            times=np.arange(0,row['duration'],.1)
            ref=labels_at(proxy['scored_reference'],times)
            values=mir_eval.chord.majmin(ref.tolist(),[row['key']+':maj']*len(times))
            valid=(ref!='X')&(values>=0)
            report['fixed_tonic_controls'].append(dict(song=row['id'],fixed_chord=row['key']+':maj',
                agreement=float(values[valid].mean()) if valid.any() else 0.))
        report['records']=[dict(song=r['song'],method=r['method'],**{
            metric:dict(agreement=r['scores'][metric]['accuracy'],
                        eligible_seconds=r['scores'][metric]['evaluated_seconds'])
            for metric in ('root','majmin')}) for r in report['records']]
    payload=[]
    for row in m['cases']:
        proxy=json.loads((OUTPUT/row['proxy']).read_text(encoding='utf-8'))
        tracks=[dict(name='Chroma proxy · NOT ground truth', chords=proxy['reference']),
                dict(name='Eligible proxy · gray = excluded',chords=proxy['scored_reference'])]
        for method,name in NAMES.items():
            result=json.loads((OUTPUT/'predictions'/method/(row['id']+'.json')).read_text(encoding='utf-8'))
            tracks.append(dict(name=name,chords=result['chords']))
        # Disagreement spots are inspection leads, never automatically called errors.
        t=np.arange(0,row['duration'],.1)
        ref=labels_at(proxy['scored_reference'],t)
        est=labels_at(tracks[2]['chords'],t)
        values=mir_eval.chord.majmin(ref.tolist(),['N' if c=='X' else c for c in est])
        different=(ref!='X')&(values==0)
        spans=[];start=None
        for i in range(len(t)+1):
            flag=bool(different[i]) if i<len(t) else False
            if flag and start is None:start=i
            if not flag and start is not None:
                end=min(row['duration'],i*.1)
                if end-start*.1>=.3:
                    spans.append(dict(start=start*.1,end=end,proxy=str(ref[start]),candidate=str(est[start])))
                start=None
        spans=sorted(spans,key=lambda s:s['end']-s['start'],reverse=True)[:5]
        payload.append(dict(**row,tracks=tracks,spots=spans,
            scores=[r for r in report['records'] if r['song']==row['id']],
            control=next(r for r in report['fixed_tonic_controls'] if r['song']==row['id'])))
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>现场和弦识别验证</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f4f1;color:#171717;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1250px;margin:auto;padding:48px 28px}h1{font-size:38px;line-height:1.2;letter-spacing:-1.2px}h1,h2,strong,th{font-weight:750}.eyebrow{letter-spacing:3px;font-size:12px}.notice{border-left:4px solid #111;padding:14px 20px;background:#fff}.stats{display:flex;gap:42px;margin:28px 0}.stats strong{display:block;font-size:29px}.card{background:white;border:1px solid #ccc;padding:26px;margin:28px 0}h2{margin:0 0 8px}a{color:#333}audio{width:100%;margin:14px 0}button{cursor:pointer;border:1px solid #aaa;background:white;padding:7px 13px;font:inherit}.controls{display:flex;gap:12px;align-items:center;margin:14px 0}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}td,th{text-align:left;padding:9px;border-bottom:1px solid #ddd}.muted,small{color:#666}.timeline{position:relative;height:52px;margin-bottom:8px;border:1px solid #ccc;background:#fafafa}.trackname{font-size:12px;font-weight:650}.chord{position:absolute;top:0;bottom:0;border-right:1px solid #bbb;overflow:hidden;white-space:nowrap;padding:7px 3px;background:#eee;font-size:12px}.chord.alt{background:#fff}.chord.unknown{background:repeating-linear-gradient(45deg,#e4e4e4,#e4e4e4 4px,#f8f8f8 4px,#f8f8f8 8px);color:#777}.chord.active{outline:2px solid #111;outline-offset:-2px;background:#d9dfcf}.cursor{position:absolute;top:0;bottom:0;border-left:2px solid #111;pointer-events:none}.ruler{display:flex;justify-content:space-between;font:12px monospace}.spots{display:flex;flex-wrap:wrap;gap:8px}.spots button{text-align:left;font-size:12px}footer{font-size:13px;margin-top:32px}@media(max-width:700px){main{padding:24px 12px}.card{padding:15px}.stats{gap:18px}h1{font-size:30px}table{font-size:12px}td,th{padding:6px 3px}}
</style><main><div class="eyebrow">CHORDSCOPE / FIELD AUDIT</div><h1>真实现场和弦识别验证</h1>
<p>Grateful Dead · Cornell University · 1977-05-08 · Jeff Stevenson 手持 Shure 57 观众录音</p>
<div class="notice"><strong>这些数值是弱参考一致率，不是人工核验准确率。</strong><br>曲谱来自 JDarks。先固定三首歌开头各 120 秒，再用独立色度算法建立曲谱词表约束参考，最后运行候选模型。过渡区、弱证据和短片段不参与计分。谱面版本和现场编配仍可能不同，尚未逐秒人工核验，也不能保证整场没有演奏错音。</div>
<div class="stats"><div><strong>3 首 / 1 场</strong>同一录音环境</div><div><strong>6 分钟</strong>模型输入总时长</div><div><strong>179.5 秒</strong>49.9% 进入参考对照</div></div>
<p>点击和弦块或分歧时间点即可定位复听。音量默认 25%。横轴是真实录音时间；三和弦约化比较不评价七、九、十一、十三和弦和低音转位。</p><div id="cases"></div>
<footer>音频和外部曲谱仅存放于本地，不随 GitHub 报告分发。SheetSage2 使用本地兼容配置，不能等同论文官方成绩。未将本批样本加入训练，也未据此替换生产模型。</footer>
<script>const cases=__DATA__;const root=document.getElementById('cases');
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x}
function fmt(t){return Math.floor(t/60)+':'+(t%60).toFixed(1).padStart(4,'0')}
for(const c of cases){const box=el('section',undefined,'card');root.append(box);box.append(el('h2',c.title));box.append(el('div',`源音轨 ${c.track} · 原长 ${fmt(c.original_duration)} · 本次 0:00–2:00`,'muted'));
const links=el('p');for(const [label,url]of [['现场来源',c.source_url],['人工曲谱',c.chart_url],['冻结参考',c.proxy]]){const a=el('a',label);a.href=url;a.target='_blank';links.append(a,document.createTextNode('　'))}box.append(links);
const table=el('table');const head=el('tr');for(const text of ['方法','根音一致率','三和弦一致率','计分时长'])head.append(el('th',text));table.append(head);for(const r of c.scores){const tr=el('tr');for(const v of [r.method,(r.root.agreement*100).toFixed(1)+'%',(r.majmin.agreement*100).toFixed(1)+'%',r.majmin.eligible_seconds.toFixed(1)+'s'])tr.append(el('td',v));table.append(tr)}box.append(table);
box.append(el('p',`恒定输出 ${c.control.fixed_chord} 的对照一致率：${(c.control.agreement*100).toFixed(1)}%。这能提示长时间主和弦片段造成的高分。`,'muted'));
const audio=el('audio');audio.controls=true;audio.preload='metadata';audio.src=c.audio;audio.volume=.25;box.append(audio);
let offset=0;const ctrl=el('div',undefined,'controls');const prev=el('button','前 60 秒'),next=el('button','后 60 秒'),position=el('span');ctrl.append(prev,next,position);box.append(ctrl);const graphs=el('div');box.append(graphs);
function seek(t){audio.currentTime=Math.max(0,t);audio.play().catch(()=>{});offset=t<60?0:60;draw()}
function draw(){graphs.replaceChildren();position.textContent=fmt(offset)+' – '+fmt(offset+60);const ruler=el('div',undefined,'ruler');for(let i=0;i<=6;i++)ruler.append(el('span',fmt(offset+i*10)));graphs.append(ruler);
for(const track of c.tracks){graphs.append(el('div',track.name,'trackname'));const line=el('div',undefined,'timeline');graphs.append(line);for(const [i,segment]of track.chords.entries()){const a=Math.max(offset,segment.start),b=Math.min(offset+60,segment.end);if(b<=a)continue;const chord=el('div',segment.label==='X'?'Excluded':segment.label,'chord '+(i%2?'alt ':'')+(segment.label==='X'?'unknown':''));chord.style.left=((a-offset)/60*100)+'%';chord.style.width=((b-a)/60*100)+'%';chord.title=`${segment.label} · ${fmt(segment.start)}–${fmt(segment.end)}`;chord.dataset.start=segment.start;chord.dataset.end=segment.end;chord.onclick=()=>seek(segment.start);line.append(chord)}const cursor=el('div',undefined,'cursor');line.append(cursor)}update()}
function update(){const t=audio.currentTime;for(const x of graphs.querySelectorAll('.chord'))x.classList.toggle('active',t>=Number(x.dataset.start)&&t<Number(x.dataset.end));for(const x of graphs.querySelectorAll('.cursor')){x.style.left=((t-offset)/60*100)+'%';x.style.display=t>=offset&&t<=offset+60?'block':'none'}}
prev.onclick=()=>{offset=0;draw()};next.onclick=()=>{offset=60;draw()};audio.ontimeupdate=()=>{if(audio.currentTime>=offset+60&&offset===0){offset=60;draw()}update()};draw();
box.append(el('p','以下为 ChordFormer 与弱参考的分歧，尚不能直接判为模型错误：'));const spots=el('div',undefined,'spots');for(const s of c.spots){const b=el('button',`${fmt(s.start)}–${fmt(s.end)} | 参考 ${s.proxy} / 模型 ${s.candidate}`);b.onclick=()=>seek(Math.max(0,s.start-1));spots.append(b)}box.append(spots);box.append(el('p',c.note,'muted'))}
</script></main></html>'''.replace('__DATA__',data)
    count=len(m['cases']);concerts=m['independent_concerts']
    seconds=sum(c['duration'] for c in m['cases']);eligible=sum(c['eligible_seconds'] for c in m['cases'])
    text=text.replace('先固定三首歌开头各 120 秒','先固定每段开头 120 秒')
    text=text.replace('<strong>3 首 / 1 场</strong>同一录音环境',
        f'<strong>{count} 段 / {concerts} 场</strong>现场诊断片段')
    text=text.replace('<strong>6 分钟</strong>',f'<strong>{seconds/60:g} 分钟</strong>')
    text=text.replace('<strong>179.5 秒</strong>49.9% 进入参考对照',
        f'<strong>{eligible:.1f} 秒</strong>{eligible/seconds*100:.1f}% 进入参考对照')
    if concerts>1:
        text=text.replace('Grateful Dead · Cornell University · 1977-05-08 · Jeff Stevenson 手持 Shure 57 观众录音',
            'Grateful Dead · Cornell / Palladium / Buffalo / Red Rocks · 四场观众录音 · 多模型对照')
    if 'sheetsage2' not in NAMES:
        text=text.replace('SheetSage2 使用本地兼容配置，不能等同论文官方成绩。',
                          '本页为实验模型输出，现场参考未经逐秒人工核验。')
    (OUTPUT/'review.html').write_text(text,encoding='utf-8')
    save(OUTPUT/'inspection-spots.json',[dict(song=c['id'],spots=c['spots']) for c in payload])
    print(OUTPUT/'review.html')


if __name__=='__main__':main()
