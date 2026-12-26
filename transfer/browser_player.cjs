'use strict';
const fs=require('node:fs');
const {chromium}=require('playwright');
const {PNG}=require('pngjs');
const {samples,inferGrid,tracker,background,foreground}=require('./pixels.cjs');
const {calibrate,opening}=require('./calibrate.cjs');

function cropOf(crop,width,height){
  const [x,y,w,h]=crop??[0,0,width,height];
  if(x<0||y<0||w<1||h<1||x+w>width||y+h>height||w*h>16000000)
    throw Error('Board crop outside the measured surface or too large');
  return [x,y,w,h];
}

// Fast path for an origin-clean canvas. Only the bitmap sampler runs in
// Chrome's isolated world. The checkpoint and action logic stay in Node.
async function canvasReader(client,opts){
  const {frameTree}=await client.send('Page.getFrameTree');
  const {executionContextId:contextId}=await client.send('Page.createIsolatedWorld',{
    frameId:frameTree.frame.id,worldName:'Board pixels'
  });
  async function evaluate(expression){
    const result=await client.send('Runtime.evaluate',{contextId,expression,returnByValue:true});
    if(result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description||'Cannot read canvas');
    return result.result.value;
  }
  await evaluate(`{
    const src=document.querySelectorAll(${JSON.stringify(opts.selector)})[${opts.canvasIndex??0}];
    if(!(src instanceof HTMLCanvasElement)) throw Error('Use --screen for non-canvas elements');
    const {width,height}=src;
    const [x,y,w,h]=(${cropOf})(${JSON.stringify(opts.crop)},width,height);
    const tmp=document.createElement('canvas'),ctx=tmp.getContext('2d',{willReadFrequently:true});
    let grid=${JSON.stringify(opts.grid)};
    globalThis.capture=()=>{
      if(!src.isConnected||width!==src.width||height!==src.height) throw Error('Canvas changed');
      if(!grid){
        tmp.width=w;tmp.height=h;
        ctx.drawImage(src,x,y,w,h,0,0,w,h);
        grid=(${inferGrid})(ctx.getImageData(0,0,w,h).data,w,h);
      }
      const a=5*grid[0],b=5*grid[1];
      if(tmp.width!==a||tmp.height!==b){tmp.width=a;tmp.height=b;}
      ctx.imageSmoothingEnabled=false;
      ctx.clearRect(0,0,a,b);
      ctx.drawImage(src,x,y,w,h,0,0,a,b);
      return {grid,colors:(${samples})(ctx.getImageData(0,0,a,b).data,a,b,...grid)};
    };
    true;
  }`);
  return ()=>evaluate('capture()');
}

async function screenReader(client,element,opts){
  const box=await element.boundingBox();
  if(!box) throw Error('Board is hidden');
  const [x,y,width,height]=cropOf(opts.crop,Math.round(box.width),Math.round(box.height));
  const {cssVisualViewport:viewport}=await client.send('Page.getLayoutMetrics');
  const left=Math.round(box.x)+x,top=Math.round(box.y)+y;
  if(left<0||top<0||left+width>viewport.clientWidth||top+height>viewport.clientHeight)
    throw Error('Fit the whole board into the viewport');
  const clip={x:left+viewport.pageX,y:top+viewport.pageY,width,height,scale:1};
  let grid=opts.grid;
  return async()=>{
    const {data}=await client.send('Page.captureScreenshot',{format:'png',clip,optimizeForSpeed:true});
    const png=PNG.sync.read(Buffer.from(data,'base64'));
    if(png.width!==width||png.height!==height) throw Error('Screen capture was clipped');
    grid??=inferGrid(png.data,width,height);
    return {grid,colors:samples(png.data,width,height,...grid)};
  };
}

async function automaticReader(client,element,opts){
  let failure;
  for(const screen of opts.screen?[true]:[false,true]){
    try{
      let encoded;
      if(!screen){
        encoded=await element.evaluate(c=>{
          if(!(c instanceof HTMLCanvasElement)||c.width*c.height>16000000) return null;
          return c.toDataURL('image/png').split(',')[1];
        });
        if(!encoded) continue;
      }else{
        const box=await element.boundingBox();
        if(!box) throw Error('Board is hidden');
        const {cssVisualViewport:v}=await client.send('Page.getLayoutMetrics');
        const clip={x:Math.round(box.x+v.pageX),y:Math.round(box.y+v.pageY),
                    width:Math.round(box.width),height:Math.round(box.height),scale:1};
        encoded=(await client.send('Page.captureScreenshot',{format:'png',clip})).data;
      }
      const png=PNG.sync.read(Buffer.from(encoded,'base64'));
      const [x,y,width,height]=cropOf(opts.crop,png.width,png.height);
      const sub=new PNG({width,height});
      PNG.bitblt(png,sub,x,y,width,height,0,0);
      const detected=calibrate(sub,opts);
      const crop=detected.crop.slice();
      crop[0]+=x;crop[1]+=y;
      const settings={...opts,screen,grid:detected.grid,crop};
      const read=await (screen?screenReader(client,element,settings):canvasReader(client,settings));
      Object.assign(opts,settings);
      if(detected.chroma) return async()=>{
        const frame=await read();
        frame.colors=frame.colors.map(c=>Math.max(...c.slice(0,3))-Math.min(...c.slice(0,3))<55?[0,0,0,0]:c);
        return frame;
      };
      return read;
    }catch(e){failure=e;}
  }
  throw failure||Error('No readable board');
}

// Locate a DOM board by visible tile geometry only. Ignore text, class
// names, element colors and any data bound to the cells.
async function tiledSurface(page,opts){
  const handle=await page.evaluateHandle(()=>{
    let best=null,area=0;
    for(const parent of document.querySelectorAll('div,section,main,ul,tbody')){
      let nodes=Array.from(parent.children);
      if(nodes.length>=6&&nodes.length<=64&&nodes.every(c=>c.children.length>=6))
        nodes=nodes.flatMap(c=>Array.from(c.children));
      const n=nodes.length;
      if(n<36||n>4096) continue;
      const box=parent.getBoundingClientRect();
      if(box.width*box.height<=area) continue;
      const tiles=nodes.map(c=>c.getBoundingClientRect());
      const first=tiles[0];
      if(first.width<5||Math.abs(first.width-first.height)>2||
         tiles.some(r=>Math.abs(r.width-first.width)>1||Math.abs(r.height-first.height)>1)) continue;
      const cols=new Set(tiles.map(r=>Math.round(r.left))).size;
      const rows=new Set(tiles.map(r=>Math.round(r.top))).size;
      if(cols*rows!==n||cols<6||rows<6||cols>64||rows>64) continue;
      const x=Math.min(...tiles.map(r=>r.left)),y=Math.min(...tiles.map(r=>r.top));
      const w=Math.max(...tiles.map(r=>r.right))-x,h=Math.max(...tiles.map(r=>r.bottom))-y;
      if(w*h<box.width*box.height*.65) continue;
      area=box.width*box.height;
      best={parent,grid:[cols,rows],crop:[x-box.left,y-box.top,w,h].map(Math.round)};
    }
    return best;
  });
  if(!await handle.evaluate(value=>!!value)) return null;
  const {grid,crop}=await handle.evaluate(({grid,crop})=>({grid,crop}));
  opts.grid??=grid;
  opts.crop??=crop;
  opts.screen=true;
  return (await handle.getProperty('parent')).asElement();
}

async function play(page,config,log){
  const {weights}=config,opts={...config.opts};
  if(opts.click) await page.getByText(opts.click,{exact:true}).first().click({timeout:10000});
  if(opts.auto&&!opts.click&&!opts.startKey&&!opts.inspect){
    const speed=page.getByRole('button',{name:/^(slow|easy|normal|fast|faster|fastest!?)$/i});
    if(await speed.count()>=2 && !await page.locator('canvas:visible').count()){
      await speed.first().click({timeout:2500});
      log.selectedSpeed=true;
    }
    const start=page.getByRole('button',{name:/^[▶►▷🎮🐍\s️]*(start game|start|play|play game|new game)$/iu});
    if(await start.count()===1){
      await start.click({timeout:3000});
      log.started=true;
      // Wait for a visible countdown over the board, without reading the
      // game clock or assuming how many seconds a countdown takes.
      await page.waitForTimeout(120);
      const until=Date.now()+5200;
      while(Date.now()<until&&await page.evaluate(()=>{
        const c=document.querySelector('canvas');
        if(!c) return false;
        const box=c.getBoundingClientRect();
        return [...document.querySelectorAll('div,span,h1,h2,h3,p')].some(el=>{
          if(el.childElementCount || !/^(1|2|3|go!?)$/i.test(el.textContent.trim())) return false;
          const r=el.getBoundingClientRect();
          return r.height>25&&r.width&&r.left<box.right&&r.right>box.left&&
            r.top<box.bottom&&r.bottom>box.top&&getComputedStyle(el).visibility==='visible';
        });
      })){
        log.countdown=true;
        await page.waitForTimeout(45);
      }
    }
  }
  let surface;
  if(opts.auto&&opts.selector==='canvas'){
    const idx=await page.locator('canvas').evaluateAll(cs=>{
      let best=-1,max=0;
      cs.forEach((c,i)=>{
        const r=c.getBoundingClientRect();
        // Avoid selecting a full-window decorative layer over a game canvas.
        const backdrop=r.width>=innerWidth*.98&&r.height>=innerHeight*.98;
        const rank=r.width*r.height*(backdrop?.05:1);
        if(rank>max&&getComputedStyle(c).visibility!=='hidden'){
          max=rank;best=i;
        }
      });
      return best;
    });
    if(idx>=0) opts.canvasIndex=idx;
    else surface=await tiledSurface(page,opts);
  }
  const element=surface??page.locator(opts.selector).nth(opts.canvasIndex??0);
  if(!surface) await element.waitFor({state:'visible',timeout:opts.auto?4500:12000});
  await element.scrollIntoViewIfNeeded();
  if(opts.wait&&!log.countdown) await page.waitForTimeout(opts.wait);
  if(opts.startKey) await page.keyboard.press(opts.startKey);
  const client=await page.context().newCDPSession(page);
  let read;
  if(opts.auto){
    try{read=await automaticReader(client,element,opts);}
    catch(error){
      if(opts.startKey||opts.inspect||opts.click||log.started||!error.message.includes('No sparse board')) throw error;
      // A canvas with a title/game-over overlay often waits for Space.
      // Never send a direction to disambiguate the board.
      await page.keyboard.press('Space');
      log.space=true;
      await page.waitForTimeout(120);
      read=await automaticReader(client,element,opts);
    }
  }else read=await (opts.screen?screenReader(client,element,opts):canvasReader(client,opts));
  const {colors,grid,initial,method}=opts.auto&&!opts.inspect?await opening(read,opts):await read();
  if(opts.auto){
    log.auto=true;
    log.wrap=opts.wrap;
    log.screen=opts.screen;
    log.crop=opts.crop;
    log.method=method;
    console.log('Auto',method??'inspection','|',opts.screen?'screen':'canvas','| crop',opts.crop.join(','));
  }
  const visible=foreground(colors,background(colors,opts.tolerance),opts.tolerance);
  console.log('Grid',grid.join('x'),'|',visible.size,'foreground cells');
  if(opts.inspect){
    for(const [p,c] of [...visible].slice(0,40))
      console.log('Column',p%grid[0],'Row',Math.floor(p/grid[0]),'#'+Buffer.from(c.slice(0,3)).toString('hex'));
    return 'inspection';
  }
  const agent=tracker(grid,colors,opts,weights,initial);
  const bg=background(colors,opts.tolerance);
  let lastPixels='';
  log.grid=grid;
  log.initial=agent.state;
  console.log('Length',agent.state.cells.length,'| Food',agent.state.food,'| Heading',agent.state.heading);
  const keys=opts.keys==='wasd'?['w','d','s','a']:['ArrowUp','ArrowRight','ArrowDown','ArrowLeft'];
  log.delay=opts.delay;
  log.version=2;
  log.target=opts.target;
  log.maxMoves=opts.maxMoves;
  const start=performance.now(),url=page.url();
  let previousKey;
  while(true){
    const before=agent.state;
    const dir=agent.choose();
    if(page.url()!==url) throw Error('Page navigated away from the board');
    if(dir!==previousKey||opts.everyKey) await page.keyboard.press(keys[dir]);
    previousKey=dir;
    const sent=performance.now();
    for(;;){
      if(!opts.screen) await page.waitForTimeout(8);
      const frame=await read();
      if(opts.debug){
        const pixels=JSON.stringify([...foreground(frame.colors,bg,opts.tolerance)].slice(0,12));
        if(pixels!==lastPixels) console.log(before.steps,dir,Math.round(performance.now()-sent),pixels);
        lastPixels=pixels;
      }
      if(agent.observe(frame.colors)) break;
      if(performance.now()-sent>=(!before.steps&&log.started?Math.max(4500,opts.timeout):opts.timeout)){
        log.unconfirmed=dir;
        return 'tracking_lost';
      }
    }
    const s=agent.state;
    if(opts.delayAt!==undefined) log.delayAt=opts.delayAt;
    log.moves.push([dir,s.cells.at(-1),s.food,s.cells.length,Math.round(performance.now()-start)]);
    log.score=s.score;
    log.growth=s.growth;
    if(s.score!==before.score) console.log('Apples',s.score,'| moves',s.steps,'| growth',s.growth);
    if(s.cells.length===grid[0]*grid[1]) return 'filled';
    if(opts.target && s.score>=opts.target) return 'target';
    if(s.stall>=grid[0]*grid[1]) return 'stall_limit';
    if(opts.maxMoves && s.steps>=opts.maxMoves) return 'move_limit';
  }
}

async function main(config){
  const {opts,sha256}=config;
  const log={sha256,wrap:opts.wrap,strictTail:opts.strictTail,screen:opts.screen,score:0,moves:[]};
  const browser=await chromium.launch({channel:'chrome',headless:opts.headless});
  try{
    const page=await browser.newPage({viewport:{width:1100,height:860}});
    await page.goto(opts.url,{waitUntil:'domcontentloaded',timeout:25000});
    log.stop=await play(page,config,log);
    console.log(log.stop,'| confirmed moves',log.moves.length,'| apples',log.score);
    if(log.stop==='tracking_lost'){
      console.error('No matching next frame. Check the grid, heading, controls, speed or game over.');
      process.exitCode=2;
    }
  }catch(error){
    if(opts.auto){
      log.stop=log.initial?'interrupted':'setup_failed';
      log.error=error.message.split('\n')[0].slice(0,180);
    }
    throw error;
  }finally{
    await browser.close();
    if(opts.out&&log.stop) fs.writeFileSync(opts.out,JSON.stringify(log),{flag:'wx'});
  }
}
module.exports={play,canvasReader,screenReader};
if(require.main===module) main(JSON.parse(fs.readFileSync(0,'utf8'))).catch(e=>{
  console.error(e.message); process.exitCode=1;
});
