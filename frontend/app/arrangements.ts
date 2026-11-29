import {chordKeys} from './chordNotation';
const natural:Record<string,number>={c:0,d:2,e:4,f:5,g:7,a:9,b:11};
export function midi(key:string){const [name,oct]=key.split('/');return 12*(Number(oct)+1)+natural[name[0]]+[...name.slice(1)].reduce((s,c)=>s+(c==='#'?1:-1),0)}
export type GuitarShape={frets:(number|null)[];fingers:(number|null)[];barre?:{fret:number;from:number;to:number}};
const shape=(frets:(number|null)[],fingers:(number|null)[],barre?:GuitarShape['barre']):GuitarShape=>({frets,fingers,barre});
const open:Record<string,GuitarShape>={
 'D:sus4':shape([null,null,0,2,3,3],[null,null,0,1,3,4]),'D:sus2':shape([null,null,0,2,3,0],[null,null,0,1,3,0]),
 'A:sus4(b7)':shape([null,0,2,0,3,0],[null,0,1,0,3,0]),'A:7sus4':shape([null,0,2,0,3,0],[null,0,1,0,3,0]),
 'C:add9':shape([null,3,2,0,3,3],[null,2,1,0,3,4]),'G:maj6':shape([3,2,0,0,0,0],[2,1,0,0,0,0]),
 'E:7':shape([0,2,0,1,0,0],[0,2,0,1,0,0]),'E:min7':shape([0,2,0,0,0,0],[0,2,0,0,0,0]),'E:maj7':shape([0,2,1,1,0,0],[0,3,1,2,0,0]),
 'C:maj':shape([null,3,2,0,1,0],[null,3,2,0,1,0]),'G:maj':shape([3,2,0,0,0,3],[2,1,0,0,0,3]),
 'A:min7':shape([null,0,2,0,1,0],[null,0,2,0,1,0]),'F:maj':shape([1,3,3,2,1,1],[1,3,4,2,1,1],{fret:1,from:0,to:5}),
 'E:min':shape([0,2,2,0,0,0],[0,2,3,0,0,0]),'F:min':shape([1,3,3,1,1,1],[1,3,4,1,1,1],{fret:1,from:0,to:5}),
 'D:7sus4':shape([null,null,0,2,1,3],[null,null,0,2,1,4]),'D:sus4(b7)':shape([null,null,0,2,1,3],[null,null,0,2,1,4]),
 'A:min':shape([null,0,2,2,1,0],[null,0,2,3,1,0]),'D:maj':shape([null,null,0,2,3,2],[null,null,0,1,3,2]),
 'A:maj':shape([null,0,2,2,2,0],[null,0,1,2,3,0]),'E:maj':shape([0,2,2,1,0,0],[0,2,3,1,0,0]),
 'D:7':shape([null,null,0,2,1,2],[null,null,0,2,1,3]),'G:7':shape([3,2,0,0,0,1],[3,2,0,0,0,1]),'C:7':shape([null,3,2,3,1,0],[null,3,2,4,1,0])};
export const tuning=[40,45,50,55,59,64];
export function guitarShape(label:string):GuitarShape|null{
 if(open[label])return open[label];const m=/^([A-G])([#b]?):(maj|min|7|min7|maj7)$/.exec(label);if(!m)return null;
 const pc=(natural[m[1].toLowerCase()]+(m[2]==='#'?1:m[2]==='b'?-1:0)+12)%12;const fret=(pc-4+12)%12;
 if(!fret)return null;
 const templates:Record<string,number[]>={maj:[0,2,2,1,0,0],min:[0,2,2,0,0,0],'7':[0,2,0,1,0,0],min7:[0,2,0,0,0,0]};
 if(m[3]==='maj7')return shape([fret,fret+2,fret+1,fret+1,fret,fret],[1,4,2,3,1,1],{fret,from:0,to:5});
 const offsets=templates[m[3]];const fingers=offsets.map((n,i)=>n===0?1:n===1?2:i===1?3:4);
 return shape(offsets.map(n=>n+fret),fingers,{fret,from:0,to:5});
}
export type SatbVoicing={keys:string[];midi:number[];reduced:boolean}|null;
const ranges=[[40,60],[48,67],[55,74],[60,81]];
export function arrangeSatb(labels:string[]):SatbVoicing[]{
 let previous:number[]|null=null;const cache=new Map<string,number[][]>();
 return labels.map(label=>{const keys=chordKeys(label);if(!keys){previous=null;return null}const values=keys.map(midi);const pcs=[...new Set(values.map(n=>(n%12+12)%12))];const bass=values[0]%12;
 let candidates=cache.get(label);
 if(!candidates){const options=ranges.map(([lo,hi],voice)=>Array.from({length:hi-lo+1},(_,i)=>lo+i).filter(n=>voice===0?n%12===bass:pcs.includes(n%12)));candidates=[];
 for(const b of options[0])for(const t of options[1])for(const a of options[2])for(const s of options[3]){if(!(b<t&&t<a&&a<s)||a-t>12||s-a>12||t-b>19)continue;const v=[b,t,a,s];const covered=new Set(v.map(n=>n%12));if(pcs.length<=4&&!pcs.every(pc=>covered.has(pc)))continue;candidates.push(v)}
 candidates.sort((a,b)=>a.reduce((s,v,i)=>s+Math.abs(v-[48,55,64,72][i]),0)-b.reduce((s,v,i)=>s+Math.abs(v-[48,55,64,72][i]),0));candidates=candidates.slice(0,150);cache.set(label,candidates)}
 if(!candidates.length){previous=null;return null}
 const score=(v:number[])=>{let value=v.reduce((s,n,i)=>s+Math.abs(n-(previous?.[i]??[48,55,64,72][i])),0);if(previous)for(let i=0;i<4;i++)for(let j=i+1;j<4;j++){const before=(previous[j]-previous[i])%12,after=(v[j]-v[i])%12;const di=v[i]-previous[i],dj=v[j]-previous[j];if([0,7].includes(before)&&before===after&&di*dj>0)value+=40}if(pcs.length>4)value+=pcs.filter(pc=>!v.some(n=>n%12===pc)).length*12;return value};
 const best=candidates.reduce((a,b)=>score(a)<=score(b)?a:b);previous=best;const spell=new Map(values.map((n,i)=>[(n%12+12)%12,keys[i].split('/')[0]]));return {midi:best,keys:best.map(n=>`${spell.get(n%12)}/${Math.floor(n/12)-1}`),reduced:pcs.length>4};
 });
}
