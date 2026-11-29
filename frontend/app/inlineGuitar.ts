import {guitarShape} from './arrangements';

export function symbolLabel(symbol:string){
 const s=symbol.replaceAll('♯','#').replaceAll('♭','b').trim();
 const m=/^([A-G][#b]?)(.*)$/.exec(s);if(!m)return s;
 const quality:Record<string,string>={'':'maj',m:'min',m7:'min7',m6:'min6','6':'maj6',m9:'min9',m11:'min11',m13:'min13'};
 const [body,bass]=m[2].split('/');return m[1]+':'+(quality[body]||body)+(bass?'/'+bass:'');
}

export function addInlineGuitars(host:HTMLElement){
 const ns='http://www.w3.org/2000/svg';
 const node=(tag:string,attrs:Record<string,string|number>,parent:Element)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));parent.appendChild(e);return e};
 host.querySelectorAll<SVGGraphicsElement>('text.abcjs-chord').forEach(text=>{
  const name=text.textContent?.trim()||'';
  if(!name||name==='.') {text.style.visibility='hidden';return}
  text.textContent=name;const box=text.getBBox();text.setAttribute('transform','translate(0,-55)');const shape=guitarShape(symbolLabel(name));
  const g=node('g',{class:'inlineguitar',transform:`translate(${box.x+box.width+8},${box.y-58})`,'aria-label':name+' guitar fingering',role:'img'},text.parentElement!);
  const title=node('title',{},g);title.textContent=shape?name+' · Suggested fingering, standard tuning':name+' · Fingering unavailable';
  if(!shape){node('rect',{x:0,y:0,width:40,height:48,fill:'white',stroke:'#ccc'},g);node('text',{x:20,y:27,'text-anchor':'middle','font-size':9,fill:'#777',stroke:'none'},g).textContent='—';return}
  const frets=shape.frets.filter((f):f is number=>f!==null&&f>0);const first=frets.length&&Math.max(...frets)>5?Math.min(...frets):1;
  for(let i=0;i<6;i++)node('line',{x1:i*7,x2:i*7,y1:12,y2:52,stroke:'#111','stroke-width':.65},g);
  for(let i=0;i<6;i++)node('line',{x1:0,x2:35,y1:12+i*8,y2:12+i*8,stroke:'#111','stroke-width':i===0&&first===1?2:.65},g);
  shape.frets.forEach((f,i)=>{if(f===null||f===0)node('text',{x:i*7,y:8,'text-anchor':'middle','font-size':8,fill:'#111',stroke:'none'},g).textContent=f===null?'×':'○';else node('circle',{cx:i*7,cy:12+(f-first+.5)*8,r:2.4,fill:'#111',stroke:'none'},g)});
  if(shape.barre)node('line',{x1:shape.barre.from*7,x2:shape.barre.to*7,y1:12+(shape.barre.fret-first+.5)*8,y2:12+(shape.barre.fret-first+.5)*8,stroke:'#111','stroke-width':4,'stroke-linecap':'round'},g);
  if(first>1)node('text',{x:40,y:20,'font-size':7,fill:'#555',stroke:'none'},g).textContent=String(first);
 });
}
