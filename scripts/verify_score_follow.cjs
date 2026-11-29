const {chromium}=require('C:/Users/hhhhh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{const b=await chromium.launch({channel:'msedge',headless:true});try{
 const p=await b.newPage({viewport:{width:1440,height:900}});const errors=[];p.on('pageerror',e=>errors.push(e.message));
 await p.addInitScript(()=>{window.scoreScrolls=[];const original=Element.prototype.scrollIntoView;Element.prototype.scrollIntoView=function(options){window.scoreScrolls.push(performance.now());return original.call(this,options)}});
 await p.goto('http://127.0.0.1:3000/?analysis=685b2e98dba24d29b3e5b4c841250be4');await p.locator('.leadscore svg').waitFor();
 await p.locator('.panel>audio').evaluate(async a=>{a.muted=true;a.currentTime=40;await a.play()});await p.waitForTimeout(1500);
 const initial=await p.evaluate(()=>window.scoreScrolls.length);if(!initial)throw Error('Automatic following did not start');
 await p.mouse.wheel(0,-1600);await p.waitForTimeout(300);const manual=await p.evaluate(()=>({calls:window.scoreScrolls.length,y:scrollY}));
 await p.waitForTimeout(3000);const during=await p.evaluate(()=>({calls:window.scoreScrolls.length,y:scrollY}));
 if(during.calls!==manual.calls||Math.abs(during.y-manual.y)>5)throw Error('Following interrupted manual scrolling');
 await p.mouse.wheel(0,-500);const reset=await p.evaluate(()=>window.scoreScrolls.length);await p.waitForTimeout(3500);
 if(await p.evaluate(()=>window.scoreScrolls.length)!==reset)throw Error('Idle timer did not reset after more input');
 await p.waitForTimeout(2200);const resumed=await p.evaluate(()=>window.scoreScrolls.length);if(resumed<=reset)throw Error('Following did not resume after five seconds');
 // Holding a drag longer than five seconds must remain in manual mode.
 await p.mouse.move(10,400);await p.mouse.down();await p.evaluate(()=>window.scrollTo({top:0,behavior:'instant'}));await p.waitForTimeout(300);const held=await p.evaluate(()=>window.scoreScrolls.length);
 await p.waitForTimeout(5500);if(await p.evaluate(()=>window.scoreScrolls.length)!==held)throw Error('Following resumed during held drag');
 await p.mouse.up();await p.waitForTimeout(5700);if(await p.evaluate(()=>window.scoreScrolls.length)<=held)throw Error('Following did not resume after releasing drag: '+JSON.stringify(await p.evaluate(()=>({y:scrollY,calls:window.scoreScrolls,audio:document.querySelector('.panel>audio').currentTime,paused:document.querySelector('.panel>audio').paused}))));
 await p.locator('.panel>audio').evaluate(a=>a.pause());if(errors.length)throw Error(errors.join('\n'));
 console.log(JSON.stringify({automaticFollow:true,manualScrollPreserved:true,idleTimerReset:true,resumeAfterFiveSeconds:true,heldDragPreserved:true,pageErrors:errors}));
}finally{await b.close()}})().catch(e=>{console.error(e);process.exit(1)});
