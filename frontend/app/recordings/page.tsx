'use client';
import {useEffect,useState} from 'react';
import Link from 'next/link';
import {useRouter} from 'next/navigation';
import AnalysisHistory,{HistoryItem} from '../AnalysisHistory';

export default function Recordings(){
 const router=useRouter();
 const [items,setItems]=useState<HistoryItem[]>([]),[loading,setLoading]=useState(true),[error,setError]=useState('');
 useEffect(()=>{
  let live=true;
  async function refresh(){try{
   const response=await fetch('/api/analyses',{cache:'no-store'});
   if(!response.ok)throw Error('Unable to load recordings. Please try again.');
   const data=await response.json();
   if(live){setItems(data);setError('')}
  }catch(e){if(live)setError(e instanceof Error?e.message:String(e))}
  finally{if(live)setLoading(false)}}
  refresh();const timer=setInterval(refresh,5000);
  return()=>{live=false;clearInterval(timer)};
 },[]);
 return <main><header><Link className="brand" href="/">◈ ChordScope<span>ROCK & JAZZ HARMONY</span></Link><Link className="secondary navigationlink" href="/">New recording ↗</Link></header>
  <section className="intro"><div><p className="eyebrow">YOUR LIBRARY</p><h1>Recent recordings</h1><p className="muted">Revisit your chord analyses. Choose a track to open its chart.</p></div></section>
  <section className="panel recordingspanel" aria-label="Recording history" aria-busy={loading}>
   {error&&<p className="error" role="alert">{error}</p>}
   {loading?<p className="muted" role="status">Loading recordings…</p>:<AnalysisHistory items={items} onSelect={item=>router.push('/?analysis='+encodeURIComponent(item.id))}/>}
  </section>
  <footer>ChordScope / From sound to harmony <Link href="/">Back to workspace</Link></footer>
 </main>;
}
