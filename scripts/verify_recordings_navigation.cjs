const {chromium}=require('C:/Users/hhhhh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:3000/');
 await page.getByRole('link',{name:'Recent recordings'}).click();await page.waitForURL('**/recordings');
 await page.locator('.recordinghistory').waitFor();
 const groups=await page.locator('.recordinggroup').count();
 const records=await (await page.request.get('http://127.0.0.1:3000/api/analyses')).json();
 const expected=new Set(records.map(x=>x.root_asset_id||x.asset_id)).size;
 if(groups!==expected)throw Error('Recording grouping mismatch');
 const record=records.find(x=>x.status==='succeeded');
 if(record){
 await page.goto('http://127.0.0.1:3000/recordings');await page.locator('.recordinghistory').waitFor();
 const group=page.locator('.recordinggroup').filter({hasText:record.recording_name||record.name}).first();
 const role={vocals:'Vocal',instrumental:'Instrumental',original:'Original'}[record.track||'original'];
 await group.getByRole('button').filter({has:page.locator('.trackbadge',{hasText:role})}).first().click();
 await page.waitForURL('**/?analysis=*');await page.locator('.panel audio').waitFor();await page.locator('.staffscore').first().waitFor();
 await page.reload();await page.locator('.staffscore').first().waitFor();
 }
 const options=await page.locator('.field select option').allTextContents();
 if(!options.includes('Other')||options.includes('Not sure'))throw Error('Incorrect style options');
 if((await page.locator('.paneltop span').textContent())!=='Chord timeline')throw Error('Incorrect timeline title');
 if(await page.locator('aside .recordinggroup').count())throw Error('History still inline');
 await page.screenshot({path:'verification/recordings-workspace.png',fullPage:false});
 await page.getByRole('link',{name:'Recent recordings'}).click();await page.locator('.recordinghistory').waitFor();
 await page.setViewportSize({width:390,height:844});
 const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
 if(overflow)throw Error('Mobile history overflows');
 await page.screenshot({path:'verification/recordings-mobile.png',fullPage:false});
 if(errors.length)throw Error(errors.join('\n'));
 console.log(JSON.stringify({groups,analyses:records.length,styleOptions:options,historyNavigation:true,chartReload:true,mobileOverflow:overflow,pageErrors:errors}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
