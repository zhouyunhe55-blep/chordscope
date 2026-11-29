'use client';
import {useEffect,useRef,useState} from 'react';
import {GuitarChart} from './InstrumentScores';
import {addInlineGuitars} from './inlineGuitar';
import useScoreFollow,{scrollToScore} from './useScoreFollow';

type Measure={index:number;start:number;end:number;score_start:number;score_end:number};
type Transcription={engine:string;duration:number;abc:string;vocal_abc:string;melody_notes:{start:number;end:number;pitch:number;track:number}[];elapsed_seconds:number;labs:{chord:string};edited_chords?:boolean;playback:{measures:Measure[]}};
type Job={status:string;asset_id?:string;error?:string;result?:Transcription};
const stamp=(t:number)=>`${Math.floor(t/60)}:${Math.floor(t%60).toString().padStart(2,'0')}`;
async function request(assetId:string,method='GET'):Promise<Job>{const r=await fetch('/api/assets/'+encodeURIComponent(assetId)+'/lead-sheet',{method});const body=await r.json();if(!r.ok)throw Error(body.detail||'Could not load lead sheet');return body}

export default function LeadSheet({assetId,time,onSeek,follow,mode='lead'}:{mode?:string;assetId?:string;time:number;onSeek:(t:number)=>void;follow:boolean}){
 const canFollow=useScoreFollow(follow);
 const [editing,setEditing]=useState(false),[draft,setDraft]=useState<{start:number;end:number;label:string}[]>([]),[saving,setSaving]=useState(false);
 const [job,setJob]=useState<Job|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[view,setView]=useState('vocal');
 const host=useRef<HTMLDivElement>(null),seek=useRef(onSeek);seek.current=onSeek;
 const [rendered,setRendered]=useState(0);
 useEffect(()=>{setJob(null);setError('');setEditing(false);if(!assetId)return;let live=true;
  request(assetId).then(j=>{if(live)setJob(j)}).catch(e=>{if(live)setError(e.message)});
  return()=>{live=false};
 },[assetId]);
 useEffect(()=>{if(!assetId||job?.status!=='running')return;let live=true;
  const timer=setInterval(()=>request(assetId).then(j=>{if(live)setJob(j)}).catch(e=>{if(live)setError(e.message)}),2500);
  return()=>{live=false;clearInterval(timer)};
 },[assetId,job?.status]);
 async function generate(){if(!assetId)return;setBusy(true);setError('');try{setJob(await request(assetId,'POST'))}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const result=job?.result;const abc=view==='vocal'?result?.vocal_abc:result?.abc;
 const chords=(result?.labs?.chord||'').trim().split('\n').filter(Boolean).map(line=>{const [a,b,label]=line.trim().split(/\s+/);return {start:Number(a),end:Number(b),label}});
 const measures=result?.playback?.measures||[];const active=measures.findIndex(m=>time>=m.start&&time<m.end);
 function goTo(t:number){onSeek(t);const index=measures.findIndex(m=>t>=m.start&&t<m.end);host.current?.querySelector('.abcjs-mm'+index)?.scrollIntoView({block:'center',behavior:'smooth'})}
 useEffect(()=>{let live=true;let observer:ResizeObserver|undefined;setError('');if(!abc||!host.current||mode!=='lead')return;
  (async()=>{const ABC=await import('abcjs');if(!live||!host.current)return;const element=host.current;let previous=0;
   const draw=()=>{const width=Math.round(element.getBoundingClientRect().width);if(width<1||width===previous)return;previous=width;
    let display=abc.replace(/name="Vocal Melody" snm="Vocal"/,view==='vocal'?'name="" snm=""':'name="Vocal" snm="Vocal"').replace(/name="Ins Melody" snm="Inst\."/,'name="Inst." snm="Inst."');
    display=display.replace('X:1','X:1\n%%staffsep 105\n%%sysstaffsep 105\n%%stafftopmargin 85');
    ABC.renderAbc(element,display,{responsive:'resize',staffwidth:Math.max(620,width-35),add_classes:true,paddingtop:80,stafftopmargin:95,
     wrap:{minSpacing:1.6,maxSpacing:2.6,preferredMeasuresPerLine:2},
     clickListener:(_note,_tune,_classes,analysis)=>{
      // abcjs measure numbers restart on each system; global mm class is used below.
      const group=analysis.selectableElement;
      const global=group?.getAttribute('class')?.match(/abcjs-mm(\d+)/);
      if(global&&measures[Number(global[1])])seek.current(measures[Number(global[1])].start);
     }});addInlineGuitars(element);setRendered(n=>n+1);
   };draw();observer=new ResizeObserver(draw);observer.observe(element);
  })().catch(e=>{if(live)setError(String(e))});
  return()=>{live=false;observer?.disconnect()};
 },[abc,mode]);
 useEffect(()=>{if(!host.current)return;host.current.querySelectorAll('.leadactive').forEach(e=>e.classList.remove('leadactive'));
  if(active<0)return;const elements=host.current.querySelectorAll('.abcjs-mm'+active);elements.forEach(e=>e.classList.add('leadactive'));
  if(canFollow&&elements.length){const el=elements[0];const box=el.getBoundingClientRect();if(box.top<80||box.bottom>innerHeight-50)scrollToScore(el)}
 },[active,canFollow,rendered]);
 async function saveChords(){if(!assetId)return;setSaving(true);setError('');try{const r=await fetch('/api/assets/'+assetId+'/lead-sheet/chords',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({chords:draft})});const data=await r.json();if(!r.ok)throw Error(data.detail||'Could not save chords');setJob(data);setEditing(false)}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setSaving(false)}}
 const running=busy||job?.status==='running';
 return <div className="leadsheet">
  <p className="hint">Melody and chords transcribed from your recording. Guitar fingerings are suggested; listen and review.</p>
  {(error||job?.error)&&<p className="error" role="alert">{error||job?.error}</p>}
  {!result&&<div className="leadintro"><h4>Turn this recording into a lead sheet</h4><p className="muted">Generate melody notes, chord symbols and bar lines from the original recording.</p><button className="primary" disabled={running||!assetId} onClick={generate}>{running?'Transcribing…':'Generate lead sheet ↗'}</button>{running&&<p role="status" className="hint">Processing the full recording. You can leave this page and return later.</p>}</div>}
  {result&&<>{mode==='lead'&&<><div className="leadtools"><label>Melody view <select aria-label="Lead sheet melody" value={view} onChange={e=>setView(e.target.value)}><option value="vocal">Vocal melody + chords</option><option value="both">Vocal & instrumental melodies + chords</option></select></label><span>{stamp(result.duration)} · {result.melody_notes.length} note events · {measures.length} bars</span></div>
   {view==='vocal'&&<p className="hint">Instrumental introductions appear as rests. Switch to both melodies to see the instrumental line.</p>}
   <div className="leadnavigation"><label>Go to bar <select aria-label="Go to lead-sheet bar" value={active<0?'':String(active)} onChange={e=>{const m=measures[Number(e.target.value)];if(m)goTo(m.start)}}><option value="" disabled>Choose a bar</option>{measures.map((m,i)=><option key={i} value={i}>Bar {i+1} · {stamp(m.start)}</option>)}</select></label><button className="secondary" onClick={()=>{const note=result.melody_notes.find(n=>view==='both'||n.track===0);if(note)goTo(note.start)}}>First melody ↗</button></div>
   <div className="leadscore" aria-label="Lead sheet with guitar diagrams"><div className="leadnotation" ref={host}/></div></>}{mode==='guitar'&&<GuitarChart chords={chords} time={time} onSeek={onSeek} follow={follow}/>}
   <div className="scoreactions"><button className="secondary" disabled={editing} onClick={()=>{setDraft(chords.map(c=>({...c})));setEditing(true)}}>Edit chords</button>{result.edited_chords&&<span className="hint">Edited chords saved</span>}<div className="exports"><span>Export</span>{['abc','mid','json'].map(f=><a key={f} href={'/api/assets/'+assetId+'/lead-sheet/export/'+f}>{f.toUpperCase()} ↓</a>)}</div></div>
   {editing&&<section className="chordeditor" aria-label="Edit chords"><h4>Edited chords</h4><p className="hint">Change a chord label or its timing. Saving updates this score and its downloads.</p><div className="tablewrap"><table><thead><tr><th>Start</th><th>End</th><th>Chord</th></tr></thead><tbody>{draft.map((c,i)=><tr key={i}><td><input aria-label={`Start ${i+1}`} type="number" min="0" step="0.01" value={c.start} onChange={e=>setDraft(d=>d.map((v,j)=>i===j?{...v,start:Number(e.target.value)}:v))}/></td><td><input aria-label={`End ${i+1}`} type="number" min="0" step="0.01" value={c.end} onChange={e=>setDraft(d=>d.map((v,j)=>i===j?{...v,end:Number(e.target.value)}:v))}/></td><td><input aria-label={`Chord ${i+1}`} value={c.label} onChange={e=>setDraft(d=>d.map((v,j)=>i===j?{...v,label:e.target.value}:v))}/></td></tr>)}</tbody></table></div><div className="editfooter"><button className="secondary" disabled={saving} onClick={()=>setEditing(false)}>Cancel</button><button className="primary" disabled={saving} onClick={saveChords}>{saving?'Saving…':'Save chords'}</button></div></section>}

  </>}
 </div>;
}
