'use strict';
const fs=require('node:fs');
const path=require('node:path');
const {geometry,makePlayer}=require('../portable_game.js');
const {adapter,SWITCH,controller}=require('./adapter.cjs');
const {readPixels,matched,observe,nextTick}=require('./vision.cjs');
const URL='https://www.google.com/fbx?fbx=snake_arcade';
// This function runs on the rendering clock in a separate JavaScript world.
// Only the canvas, visible scoreboard and ordinary key events cross the boundary.
async function play(canvas,config,log){
  const keys=['ArrowUp','ArrowRight','ArrowDown','ArrowLeft'];
  function press(direction){
    const key=keys[direction],keyCode=[38,39,40,37][direction];
    for(const type of ['keydown','keyup']){
      document.activeElement.dispatchEvent(new KeyboardEvent(type,{
        key,code:key,keyCode,which:keyCode,bubbles:true,cancelable:true
      }));
    }
  }
  const board=geometry(17,15);
  const decide=controller(board,config.weights,log.releaseUntil);
  let frame=readPixels(canvas,null);
  const {grid}=frame;
  if(!frame.eyes || Math.abs(frame.x-3)>.35 || Math.abs(frame.y-7)>.35 || frame.apple<0)
    throw Error('Unexpected starting position. Use the default colors and classic mode.');
  const head=Math.round(frame.y)*17+Math.round(frame.x);
  const cells=[head-2,head-1,head];
  let dir=1,food=frame.apple,stall=0,previous=-1;
  const start=performance.now();
  let last=start,expected=start+60;
  console.log('Connected to Google Snake. Playing the default 17 x 15 board.');
  log.grid=grid;
  for(;;){
    const from=cells.at(-1);
    const {action,direction:next}=decide({cells,food,stall,previous,heading:dir});
    const to=board.nb[from*8+2*next];
    const now=performance.now();
    const move={ms:Math.round(now-start),from,food,action,dir:next};
    log.moves.push(move);
    if(next!==dir || log.moves.length===1) press(next);
    dir=next;
    if(to===board.size || cells.slice(1).includes(to)) return 'policy_collision';
    const eating=to===food;
    let attempts=0;
    for(;;){
      // Default speed is about 135 ms/cell. During a blink the white-pixel
      // centroid can jump half a cell. Gate implausibly early readings and
      // gently re-align the sampling window to confirmed visual observations.
      await new Promise(requestAnimationFrame);
      if(performance.now()<expected-45) continue;
      attempts++;
      frame=readPixels(canvas,{grid,to});
      const seenAt=performance.now(), delay=seenAt-expected;
      const signal=observe(frame,from,dir,delay,to===cells[0]);
      const foodMatches=eating ? (cells.length+1===board.size ?
        frame.apple===-1 : frame.apple>=0 && frame.apple!==food) : frame.apple===food;
      if(seenAt-last>650 && (!signal || !foodMatches)){
        log.lastFrame=frame;
        log.lastLag=Math.round(delay);
        if(to===cells[0]) return 'tail_contact';
        return 'tracking_lost';
      }
      if(!signal || !foodMatches) continue;
      move.lag=Math.round(delay);
      move.samples=attempts;
      if(signal==='eyes') move.seen=[Math.round(frame.x*100),Math.round(frame.y*100)];
      else move.blue=frame.blue;
      move.apple=frame.apple;
      last=seenAt;
      expected=nextTick(frame,from,dir,expected,seenAt);
      break;
    }
    if(eating){
      if(previous===to) previous=-1;
      food=frame.apple;
      stall=0;
      log.score++;
      console.log('Apples',log.score,'Moves',log.moves.length);
    }else{
      previous=cells.shift(); stall++;
    }
    cells.push(to);
    if(cells.length===board.size) return 'filled';
    if(config.target && log.score>=config.target) return 'target';
    if(stall>=board.size) return 'stall_limit';
  }
}

async function runInChrome(page,config,log){
  await page.goto(URL,{waitUntil:'domcontentloaded'});
  await page.getByRole('button',{name:'Play',exact:true}).click({timeout:15000});
  await page.locator('canvas:visible').first().waitFor({timeout:5000});
  await page.waitForTimeout(650);
  const client=await page.context().newCDPSession(page);
  const {frameTree}=await client.send('Page.getFrameTree');
  const {executionContextId}=await client.send('Page.createIsolatedWorld',{
    frameId:frameTree.frame.id,worldName:'Snake observations'
  });
  page.on('console',msg=>{
    if(/^(Connected to Google Snake|Apples )/.test(msg.text())) console.log(msg.text());
  });
  // Bundle our own source and numeric weights only. No site scripts or globals.
  const source=[geometry,makePlayer,adapter,controller,readPixels,matched,observe,nextTick,play].join('\n');
  const expression=`(async()=>{
    'use strict';
    const turn=[0,6,2];
    ${source}
    const canvas=[...document.querySelectorAll('canvas')].find(c=>c.getClientRects().length);
    const log=${JSON.stringify(log)};
    log.stop=await play(canvas,${JSON.stringify({weights:config.weights,target:config.target})},log);
    return log;
  })()`;
  // Capture the rendered tab independently of the control loop.
  const times=[];
  if(config.record){
    fs.mkdirSync(config.record);
    client.on('Page.screencastFrame',({data,metadata,sessionId})=>{
      client.send('Page.screencastFrameAck',{sessionId}).catch(()=>{});
      if(times.length && metadata.timestamp-times.at(-1)<0.06) return;
      const file=String(times.length).padStart(6,'0')+'.jpg';
      fs.writeFileSync(path.join(config.record,file),Buffer.from(data,'base64'));
      times.push(metadata.timestamp);
    });
    await client.send('Page.startScreencast',{format:'jpeg',quality:94,everyNthFrame:2});
  }
  let reply;
  try{
    reply=await client.send('Runtime.evaluate',{
      expression,contextId:executionContextId,awaitPromise:true,returnByValue:true
    });
  }finally{
    if(config.record){
      await client.send('Page.stopScreencast');
      fs.writeFileSync(path.join(config.record,'timestamps.json'),JSON.stringify(times));
    }
  }
  if(reply.exceptionDetails) throw Error(reply.exceptionDetails.exception?.description||'Controller failed');
  Object.assign(log,reply.result.value);
}

async function main(){
  let chromium;
  try{ ({chromium}=require('playwright')); }
  catch{ throw Error('Run npm install in the project directory first'); }
  const config=JSON.parse(fs.readFileSync(0,'utf8'));
  config.strictTail=true;
  const log={url:URL,sha256:config.sha256,target:config.target,score:0,moves:[],strictTail:config.strictTail,
             releaseUntil:config.legacy?0:SWITCH,clockVersion:3,
             started:new Date().toISOString(),headless:config.headless};
  const browser=await chromium.launch({channel:'chrome',headless:config.headless});
  log.browser=browser.version();
  try{
    const page=await browser.newPage({viewport:{width:960,height:800},locale:'en-US'});
    await runInChrome(page,config,log);
    log.displayed=await page.locator('body').innerText({timeout:1500}).then(s=>s.trim().split(/\s+/)[0]);
    console.log(log.stop,'tracked',log.score,'displayed',log.displayed);
    if(log.displayed!==String(log.score)||log.stop==='tracking_lost') process.exitCode=2;
  }finally{
    await browser.close();
    if(config.out && log.stop) fs.writeFileSync(config.out,JSON.stringify(log),{flag:'wx'});
  }
}
main().catch(e=>{console.error(e.message); process.exitCode=1;});
