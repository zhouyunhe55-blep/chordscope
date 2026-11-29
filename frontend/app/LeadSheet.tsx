'use client';
import {useEffect,useRef,useState} from 'react';
import useScoreFollow,{scrollToScore} from './useScoreFollow';

type Measure={index:number;start:number;end:number;score_start:number;score_end:number};
type Transcription={engine:string;duration:number;abc:string;vocal_abc:string;melody_notes:{start:number;end:number;pitch:number;track:number}[];elapsed_seconds:number;playback:{measures:Measure[]}};
type Job={status:string;asset_id?:string;error?:string;result?:Transcription};
const stamp=(t:number)=>`${Math.floor(t/60)}:${Math.floor(t%60).toString().padStart(2,'0')}`;
async function request(assetId:string,method='GET'):Promise<Job>{const r=await fetch('/api/assets/'+encodeURIComponent(assetId)+'/lead-sheet',{method});const body=await r.json();if(!r.ok)throw Error(body.detail||'Could not load lead sheet');return body}

export default function LeadSheet({assetId,time,onSeek,follow}:{assetId?:string;time:number;onSeek:(t:number)=>void;follow:boolean}){
 const canFollow=useScoreFollow(follow);
 const [job,setJob]=useState<Job|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[view,setView]=useState('vocal');
 const host=useRef<HTMLDivElement>(null),seek=useRef(onSeek);seek.current=onSeek;
 const [rendered,setRendered]=useState(0);
 useEffect(()=>{setJob(null);setError('');if(!assetId)return;let live=true;
  request(assetId).then(j=>{if(live)setJob(j)}).catch(e=>{if(live)setError(e.message)});
  return()=>{live=false};
 },[assetId]);
 useEffect(()=>{if(!assetId||job?.status!=='running')return;let live=true;
  const timer=setInterval(()=>request(assetId).then(j=>{if(live)setJob(j)}).catch(e=>{if(live)setError(e.message)}),2500);
  return()=>{live=false;clearInterval(timer)};
 },[assetId,job?.status]);
 async function generate(){if(!assetId)return;setBusy(true);setError('');try{setJob(await request(assetId,'POST'))}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const result=job?.result;const abc=view==='vocal'?result?.vocal_abc:result?.abc;
 const measures=result?.playback?.measures||[];const active=measures.findIndex(m=>time>=m.start&&time<m.end);
 function goTo(t:number){onSeek(t);const index=measures.findIndex(m=>t>=m.start&&t<m.end);host.current?.querySelector('.abcjs-mm'+index)?.scrollIntoView({block:'center',behavior:'smooth'})}
 useEffect(()=>{let live=true;let observer:ResizeObserver|undefined;setError('');if(!abc||!host.current)return;
  (async()=>{const ABC=await import('abcjs');if(!live||!host.current)return;const element=host.current;let previous=0;
   const draw=()=>{const width=Math.round(element.getBoundingClientRect().width);if(width<1||width===previous)return;previous=width;
    const display=abc.replace(/name="Vocal Melody" snm="Vocal"/,view==='vocal'?'name="" snm=""':'name="Vocal" snm="Vocal"').replace(/name="Ins Melody" snm="Inst\."/,'name="Inst." snm="Inst."');
    ABC.renderAbc(element,display,{responsive:'resize',staffwidth:Math.max(620,width-35),add_classes:true,
     wrap:{minSpacing:1.6,maxSpacing:2.6,preferredMeasuresPerLine:4},
     clickListener:(_note,_tune,_classes,analysis)=>{
      // abcjs measure numbers restart on each system; global mm class is used below.
      const group=analysis.selectableElement;
      const global=group?.getAttribute('class')?.match(/abcjs-mm(\d+)/);
      if(global&&measures[Number(global[1])])seek.current(measures[Number(global[1])].start);
     }});setRendered(n=>n+1);
   };draw();observer=new ResizeObserver(draw);observer.observe(element);
  })().catch(e=>{if(live)setError(String(e))});
  return()=>{live=false;observer?.disconnect()};
 },[abc]);
 useEffect(()=>{if(!host.current)return;host.current.querySelectorAll('.leadactive').forEach(e=>e.classList.remove('leadactive'));
  if(active<0)return;const elements=host.current.querySelectorAll('.abcjs-mm'+active);elements.forEach(e=>e.classList.add('leadactive'));
  if(canFollow&&elements.length){const el=elements[0];const box=el.getBoundingClientRect();if(box.top<80||box.bottom>innerHeight-50)scrollToScore(el)}
 },[active,canFollow,rendered]);
 const running=busy||job?.status==='running';
 return <div className="leadsheet">
  <p className="hint">SheetSage2 · Audio-transcribed melody + chord symbols · Model-estimated rhythm and key · Review before performing.</p>
  {(error||job?.error)&&<p className="error" role="alert">{error||job?.error}</p>}
  {!result&&<div className="leadintro"><h4>Turn this recording into a lead sheet</h4><p className="muted">Generate melody notes, chord symbols and bar lines from the original recording.</p><button className="primary" disabled={running||!assetId} onClick={generate}>{running?'Transcribing on GPU…':'Generate lead sheet ↗'}</button>{running&&<p role="status" className="hint">Processing the full recording. You can leave this page and return later.</p>}</div>}
  {result&&<><div className="leadtools"><label>Melody view <select aria-label="Lead sheet melody" value={view} onChange={e=>setView(e.target.value)}><option value="vocal">Vocal melody + chords</option><option value="both">Vocal & instrumental melodies + chords</option></select></label><span>{stamp(result.duration)} · {result.melody_notes.length} note events · {measures.length} bars</span></div>
   {view==='vocal'&&<p className="hint">Instrumental introductions appear as rests. Switch to both melodies to see the instrumental line.</p>}
   <div className="leadnavigation"><label>Go to bar <select aria-label="Go to lead-sheet bar" value={active<0?'':String(active)} onChange={e=>{const m=measures[Number(e.target.value)];if(m)goTo(m.start)}}><option value="" disabled>Choose a bar</option>{measures.map((m,i)=><option key={i} value={i}>Bar {i+1} · {stamp(m.start)}</option>)}</select></label><button className="secondary" onClick={()=>{const note=result.melody_notes.find(n=>view==='both'||n.track===0);if(note)goTo(note.start)}}>First melody ↗</button></div>
   <div className="leadscore" aria-label="SheetSage2 lead sheet"><div className="leadnotation" ref={host}/></div>
   <div className="exports"><span>Download transcription</span>{['abc','mid','json'].map(f=><a key={f} href={'/api/assets/'+assetId+'/lead-sheet/export/'+f}>{f.toUpperCase()} ↓</a>)}</div>
  </>}
 </div>;
}
