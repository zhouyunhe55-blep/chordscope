const templates:Record<string,number[]>={maj:[0,4,7],min:[0,3,7],'7':[0,4,7,10],maj7:[0,4,7,11],min7:[0,3,7,10],dim:[0,3,6],dim7:[0,3,6,9],hdim7:[0,3,6,10],aug:[0,4,8],sus2:[0,2,7],sus4:[0,5,7],'5':[0,7],maj6:[0,4,7,9],'6':[0,4,7,9],min6:[0,3,7,9],minmaj7:[0,3,7,11],add9:[0,4,7,14],'9':[0,4,7,10,14],maj9:[0,4,7,11,14],min9:[0,3,7,10,14],'11':[0,4,7,10,14,17],min11:[0,3,7,10,14,17],'13':[0,4,7,10,14,17,21],min13:[0,3,7,10,14,17,21]};
const pitch:Record<string,number>={C:0,D:2,E:4,F:5,G:7,A:9,B:11};
function chordStructure(label:string){
 const match=/^([A-G])([#b]?):([^/]+)(?:\/([^/]+))?$/.exec(label);if(!match)return null;
 const [,letter,accidental,body,bass]=match;const root=60+pitch[letter]+(accidental==='#'?1:accidental==='b'?-1:0);const quality=body.split('(')[0];
 const base=templates[quality]??(quality==='1'?[0]:null);if(!base)return null;
 const diatonic=[0,2,4,5,7,9,11];const degree=(text:string)=>{const d=/^([b#]*)([1-9][0-9]*)$/.exec(text);if(!d)return null;const n=Number(d[2])-1;return {step:n,semitones:diatonic[n%7]+12*Math.floor(n/7)+[...d[1]].reduce((s,c)=>s+(c==='#'?1:-1),0)}};
 const steps:Record<number,number>={0:0,2:1,3:2,4:2,5:3,6:4,7:4,8:4,9:quality==='dim7'?6:5,10:6,11:6,14:8,17:10,21:12};let tones=base.map(n=>({semitones:n,step:steps[n]}));
 const mods=/\(([^)]+)\)/.exec(body)?.[1].split(',')||[];
 for(const mod of mods){const remove=mod.startsWith('*');const d=degree(remove?mod.slice(1):mod);if(!d)return null;tones=tones.filter(t=>t.step!==d.step);if(!remove)tones.push(d)}
 const letters=['C','D','E','F','G','A','B'];const rootIndex=letters.indexOf(letter);
 const spell=(step:number,midi:number)=>{const index=rootIndex+step;const l=letters[index%7];const oct=4+Math.floor(index/7);const alter=midi-(12*(oct+1)+pitch[l]);return `${l.toLowerCase()}${alter>0?'#'.repeat(alter):'b'.repeat(-alter)}/${oct}`};
 const keys=tones.sort((a,b)=>a.semitones-b.semitones).map(t=>spell(t.step,root+t.semitones));let bassName='';
 if(bass){const d=degree(bass);if(d){const key=spell(d.step,root+d.semitones);bassName=key.split('/')[0];keys.unshift(bassName+'/3')}else if(/^[A-G][#b]?$/.test(bass)){bassName=bass;keys.unshift(bass.toLowerCase()+'/3')}else return null}
 return {keys,bassName:bassName?bassName[0].toUpperCase()+bassName.slice(1):'',quality,body,rootName:letter+accidental};
}
export function chordKeys(label:string):string[]|null{return chordStructure(label)?.keys||null}
export function chordSymbol(label:string){
 if(label==='N')return 'N.C.';if(label==='X')return '?';
 const structure=chordStructure(label);const [root,tail='maj']=label.split(':');const [q,bass]=tail.split('/');
 const names:Record<string,string>={maj:'',min:'m',min7:'m7',maj7:'maj7',hdim7:'m7♭5',dim:'dim',dim7:'dim7',aug:'aug',sus2:'sus2',sus4:'sus4',maj6:'6',min6:'m6',minmaj7:'m(maj7)'};
 if(q==='sus4(b7)')return root+'7sus4'+((structure?.bassName||bass)?'/'+(structure?.bassName||bass):'');
 const quality=q.split('(')[0];return root+(names[quality]??quality)+(q.includes('(')?q.slice(q.indexOf('(')):'')+((structure?.bassName||bass)?'/'+(structure?.bassName||bass):'');
}

let fonts:Promise<void>|undefined;
export function loadFonts(){return fonts??=(async()=>{for(const name of ['Bravura','Academico']){const f=new FontFace(name,`url(/fonts/${name.toLowerCase()}.woff2)`);await f.load();document.fonts.add(f)}})()}
