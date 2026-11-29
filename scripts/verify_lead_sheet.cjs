const {chromium}=require('C:/Users/hhhhh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{const browser=await chromium.launch({channel:'msedge',headless:true});try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 const records=await (await page.request.get('http://127.0.0.1:3000/api/analyses')).json();
 const item=records.find(r=>r.asset_id==='d2504b6ccca34a54bd40dbba2fa7a3b3'&&r.status==='succeeded');if(!item)throw Error('Demo recording missing');
 await page.goto('http://127.0.0.1:3000/?analysis='+item.id);await page.locator('.leadscore svg').first().waitFor({timeout:60000});
 const notes=await page.locator('.leadscore .abcjs-note').count();if(notes<50)throw Error('Missing melody notes');
 const options=await page.locator('.staffscore').last().locator('.chartcontrols select option').allTextContents();if(options.some(s=>/SATB/.test(s)))throw Error('SATB option still present');
 await page.locator('.leadsheet').last().getByRole('button',{name:'First melody'}).click();
 const audioTime=await page.locator('.panel>audio').evaluate(a=>a.currentTime);if(audioTime<29)throw Error('Incorrect first melody seek');
 const bar=page.locator('.leadscore .abcjs-note.abcjs-mm30').first();await bar.scrollIntoViewIfNeeded();await page.screenshot({path:'verification/lead-sheet-desktop.png'});
 await bar.click({force:true});const clicked=await page.locator('.panel>audio').evaluate(a=>a.currentTime);if(Math.abs(clicked-35.94)>.1)throw Error('Wrong score click mapping');
 await page.getByRole('combobox',{name:'Lead sheet melody'}).last().selectOption('both');await page.waitForTimeout(500);
 const fullNotes=await page.locator('.leadscore .abcjs-note').count();if(fullNotes<=notes)throw Error('Missing instrumental melody');
 for(const fmt of ['abc','mid','json']){const r=await page.request.get('http://127.0.0.1:3000/api/assets/'+item.asset_id+'/lead-sheet/export/'+fmt);if(!r.ok())throw Error('Download failed: '+fmt)}
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(500);await page.locator('.leadscore').last().scrollIntoViewIfNeeded();await page.screenshot({path:'verification/lead-sheet-mobile.png'});if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Page overflow');
 if(errors.length)throw Error(errors.join('\n'));
 console.log(JSON.stringify({analysisId:item.id,url:'http://127.0.0.1:3000/?analysis='+item.id,vocalNoteElements:notes,fullNoteElements:fullNotes,firstMelodySeek:audioTime,clickedMeasureSeek:clicked,errors}));
 }finally{await browser.close()}})().catch(e=>{console.error(e);process.exit(1)});
