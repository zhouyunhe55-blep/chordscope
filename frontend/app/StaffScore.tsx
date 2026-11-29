'use client';
import {useState} from 'react';
import LeadSheet from './LeadSheet';
import type {Rhythm} from './RhythmControls';
export {chordKeys,chordSymbol} from './chordNotation';
export type ScoreChord={start:number;end:number;label:string};
export default function StaffScore({assetId,time,onSeek,title='Your score',followPlayback=true,preferredView='lead'}:{assetId?:string;chords:ScoreChord[];time:number;onSeek:(t:number)=>void;title?:string;followPlayback?:boolean;preferredView?:'guitar'|'lead'|'voicing';rhythm?:Rhythm|null}){
 const [follow,setFollow]=useState(true),[mode,setMode]=useState(preferredView==='guitar'?'guitar':'lead');
 return <section className="staffscore"><div className="chartheading"><h3>{title}</h3></div><div className="chartcontrols"><select aria-label="Score view" value={mode} onChange={e=>setMode(e.target.value)}><option value="lead">Lead sheet + guitar diagrams</option><option value="guitar">Guitar chord diagrams</option></select><label><input type="checkbox" checked={follow} onChange={e=>setFollow(e.target.checked)}/> Follow playback</label></div><LeadSheet assetId={assetId} time={time} onSeek={onSeek} follow={follow&&followPlayback} mode={mode}/></section>;
}
