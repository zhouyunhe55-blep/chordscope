'use client';
import {useEffect,useState} from 'react';

// Shared by all charts so one chart's automatic scroll is not treated as manual
// input by another chart on the same page.
let automaticScrollUntil=0;
export function scrollToScore(element:Element){
 automaticScrollUntil=Date.now()+1200;
 element.scrollIntoView({block:'center',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'});
}

export default function useScoreFollow(enabled:boolean){
 const [paused,setPaused]=useState(false);
 useEffect(()=>{
  let timer:ReturnType<typeof setTimeout>|undefined;
  const pointers=new Set<number>();let touching=false;
  const defer=()=>{
   setPaused(true);clearTimeout(timer);
   if(!pointers.size&&!touching)timer=setTimeout(()=>setPaused(false),5000);
  };
  const down=(event:PointerEvent)=>{pointers.add(event.pointerId);defer()};
  const move=(event:PointerEvent)=>{if(pointers.has(event.pointerId)||event.buttons)defer()};
  const up=(event:PointerEvent)=>{pointers.delete(event.pointerId);defer()};
  const touchStart=()=>{touching=true;defer()};
  const touchEnd=(event:TouchEvent)=>{touching=event.touches.length>0;defer()};
  const scroll=()=>{if(Date.now()>=automaticScrollUntil)defer()};
  const blur=()=>{pointers.clear();touching=false;defer()};
  const options={capture:true,passive:true};
  window.addEventListener('wheel',defer,options);
  window.addEventListener('keydown',defer,options);
  window.addEventListener('pointerdown',down,options);
  window.addEventListener('pointermove',move,options);
  window.addEventListener('pointerup',up,options);
  window.addEventListener('pointercancel',up,options);
  window.addEventListener('touchstart',touchStart,options);
  window.addEventListener('touchmove',defer,options);
  window.addEventListener('touchend',touchEnd,options);
  window.addEventListener('touchcancel',touchEnd,options);
  window.addEventListener('scroll',scroll,options);
  window.addEventListener('blur',blur);
  return()=>{
   clearTimeout(timer);
   window.removeEventListener('wheel',defer,true);
   window.removeEventListener('keydown',defer,true);
   window.removeEventListener('pointerdown',down,true);
   window.removeEventListener('pointermove',move,true);
   window.removeEventListener('pointerup',up,true);
   window.removeEventListener('pointercancel',up,true);
   window.removeEventListener('touchstart',touchStart,true);
   window.removeEventListener('touchmove',defer,true);
   window.removeEventListener('touchend',touchEnd,true);
   window.removeEventListener('touchcancel',touchEnd,true);
   window.removeEventListener('scroll',scroll,true);
   window.removeEventListener('blur',blur);
  };
 },[]);
 return enabled&&!paused;
}
