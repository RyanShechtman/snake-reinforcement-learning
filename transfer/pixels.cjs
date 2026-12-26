'use strict';
const {geometry}=require('../portable_game.js');
const {controller}=require('./adapter.cjs');

// Estimate square tile pitch from repeated horizontal and vertical color runs.
// Ambiguous crops and non-square cells can always supply explicit dimensions.
function inferGrid(rgba,w,h){
  const runs=new Map();
  const color=i=>rgba[i]|rgba[i+1]<<8|rgba[i+2]<<16|rgba[i+3]<<24;
  // A gap between two sprites can be an exact multiple of the pitch.
  // Exclude the dominant flat backdrop without dropping checkerboard runs.
  let common,votes=0,total=0;
  for(let i=0;i<rgba.length;i+=20){
    const value=color(i);
    if(!votes) common=value;
    votes+=value===common?1:-1;
    total++;
  }
  let count=0;
  for(let i=0;i<rgba.length;i+=20) count+=Number(color(i)===common);
  if(count<total*.65) common=null;
  function scan(start,step,length){
    let run=1;
    for(let j=1,i=start+step;j<=length;j++,i+=step){
      if(j<length&&rgba[i]===rgba[i-step]&&rgba[i+1]===rgba[i-step+1]&&
         rgba[i+2]===rgba[i-step+2]&&rgba[i+3]===rgba[i-step+3]) run++;
      else{
        if(run>=4 && run<=Math.min(w,h)/6 && color(i-step)!==common)
          runs.set(run,1+(runs.get(run)||0));
        run=1;
      }
    }
  }
  for(let y=0;y<h;y+=2) scan(4*w*y,4,w);
  for(let x=0;x<w;x+=2) scan(4*x,4*w,h);
  let best=0,grid;
  for(let cols=6;cols<=64;cols++){
    const pitch=w/cols,rows=Math.round(h/pitch);
    if(rows<6||rows>64||pitch<5||Math.abs(h-pitch*rows)>1) continue;
    let votes=0;
    for(const [width,n] of runs){
      const gap=pitch-width;
      if(gap>=-.5 && gap<=pitch*.38) votes+=n*width/(1+Math.abs(gap)*.25);
    }
    // Prefer whole bitmap pixels when both a sprite and its one-pixel
    // gutter fit. A fractional pitch drifts onto the wrong column.
    if(!Number.isInteger(pitch)) votes*=.55;
    if(votes>best){best=votes;grid=[cols,rows];}
  }
  if(!grid) throw Error('No reliable grid. Supply --grid COLSxROWS and crop off the HUD.');
  return grid;
}

// Use a 3x3 patch around the center of each cell. Alpha is a separate
// channel so a transparent background stays distinct from an opaque black tile.
function samples(data,w,h,cols,rows){
  const result=[];
  for(let y=0;y<rows;y++) for(let x=0;x<cols;x++){
    const c=[0,0,0,0];
    for(let j=1;j<=3;j++) for(let i=1;i<=3;i++){
      const pos=4*(Math.floor((y+(j+.5)/5)*h/rows)*w+Math.floor((x+(i+.5)/5)*w/cols));
      for(let k=0;k<4;k++) c[k]+=data[pos+k];
    }
    result.push(c.map(v=>Math.round(v/9)));
  }
  return result;
}

function distance(a,b){
  return Math.max(...a.map((v,i)=>Math.abs(v-b[i])));
}

function background(colors,tolerance){
  const counts=new Map();
  for(const c of colors){
    const key=c.join();
    const group=counts.get(key)||{c,n:0};
    group.n++;
    counts.set(key,group);
  }
  const [a,b]=[...counts.values()].sort((a,b)=>b.n-a.n);
  const bg=[a.c];
  if(b && b.n>=colors.length*.32) bg.push(b.c);
  if(colors.filter(c=>bg.some(b=>distance(c,b)<=tolerance)).length<colors.length*.65)
    throw Error('Background is ambiguous. Start on a sparse board and check the crop.');
  return bg;
}

function foreground(colors,bg,tolerance){
  const visible=new Map();
  colors.forEach((c,p)=>{
    if(!bg.some(b=>distance(c,b)<=tolerance)) visible.set(p,c);
  });
  return visible;
}

function chain(board,points){
  const occupied=new Set(points);
  if(points.length===1) return points;
  const links=new Map();
  for(const p of points){
    const adjacent=[0,2,4,6].map(d=>board.nb[p*8+d]).filter(q=>occupied.has(q));
    if(!adjacent.length||adjacent.length>2) return null;
    links.set(p,adjacent);
  }
  const start=points.find(p=>links.get(p).length===1);
  if(start===undefined) return null;
  const path=[start];
  while(path.length<points.length){
    const next=links.get(path.at(-1)).find(p=>p!==path.at(-2));
    if(next===undefined) return null;
    path.push(next);
  }
  return path;
}

function identify(board,visible,opts){
  const points=[...visible.keys()];
  if(points.length<2||points.length>128) throw Error('Expected an opening snake and one visible apple');
  const candidates=[];
  for(const food of points){
    const color=visible.get(food);
    if(opts.food && distance(color.slice(0,3),opts.food)>opts.tolerance) continue;
    const path=chain(board,points.filter(p=>p!==food));
    if(!path) continue;
    // Prefer an apple whose appearance differs from every body segment.
    const separation=Math.min(...path.map(p=>distance(visible.get(p),color)));
    candidates.push({food,path,separation});
  }
  candidates.sort((a,b)=>b.separation-a.separation);
  if(!candidates.length) throw Error('No simple opening body found. Check --grid, --crop and --food.');
  if(candidates.length>1 && candidates[0].separation-candidates[1].separation<=opts.tolerance)
    throw Error('Ambiguous food. Inspect the opening, then set --food RRGGBB.');
  const {food,path}=candidates[0];
  if(path.length===1) return {cells:path,food,heading:opts.heading??1};
  const directions=[path,path.slice().reverse()].map(cells=>{
    const heading=[0,1,2,3].find(d=>board.nb[cells.at(-2)*8+2*d]===cells.at(-1));
    const contrast=distance(visible.get(cells.at(-1)),visible.get(cells.at(-2)));
    return {cells,heading,contrast};
  }).filter(a=>opts.heading==null||a.heading===opts.heading).sort((a,b)=>b.contrast-a.contrast);
  if(!directions.length||directions.length>1&&directions[0].contrast-directions[1].contrast<=opts.tolerance)
    throw Error('Ambiguous head. Set --heading up, right, down or left.');
  const {cells,heading}=directions[0];
  return {cells,food,heading};
}

// Account for one irrevocable command in the input queue. There is no
// branching or scoring of future moves. When the queued tick eats, the next
// food location isn't visible yet. Older logs reused the pre-meal frame.
function policyInput(board,state,queued,opts){
  const measured={...state,tailBlocked:opts.strictTail||state.pending};
  if(!opts.delay) return measured;
  const to=board.nb[state.cells.at(-1)*8+2*queued];
  const eating=to===state.food;
  if(to===board.size || (eating && opts.legacyMeal)) return measured;
  const grows=state.pending || (eating && state.growth==='immediate');
  const body=state.cells.slice(grows?0:1);
  if(body.includes(to)) return measured;
  body.push(to);
  if(eating && body.length<board.size)
    return {cells:body,heading:queued,food:null,stall:0,unseenFood:true,
            tailBlocked:opts.strictTail||state.growth!=='immediate'};
  if(eating) return measured;
  return {cells:body,heading:queued,food:state.food,stall:state.stall+1,tailBlocked:opts.strictTail};
}

// Reads only measured occupied cells. Do not commit a proposed move until
// the entire footprint, growth and apple transition agree with the frame.
function tracker(grid,colors,opts,weights,opening){
  const board=geometry(...grid,opts.wrap);
  const bg=background(colors,opts.tolerance);
  const read=values=>foreground(values,bg,opts.tolerance);
  const first=read(colors);
  const initial=opening??identify(board,first,opts);
  const contrast=c=>Math.min(...bg.map(b=>distance(b,c)));
  const strength=initial.cells.map(p=>contrast(first.get(p)));
  const floor=Math.min(55,Math.min(...strength)*.55,contrast(first.get(initial.food))*.55);
  // Keep the thresholds learned from the sparse opening. A glow or a burst
  // of particles often has the food hue but only a fraction of its contrast.
  function suppressGlow(now,previousFood){
    const food=first.get(initial.food);
    const fruitStrength=contrast(food);
    const channel=food.indexOf(Math.max(...food.slice(0,3)));
    const distinct=food[channel]>155&&initial.cells.every(p=>first.get(p)[channel]<food[channel]*.72);
    for(const [p,c] of now){
      if(contrast(c)<floor){ now.delete(p);continue; }
      if(p!==previousFood&&distinct&&c[channel]===Math.max(...c.slice(0,3))&&
         contrast(c)<fruitStrength*.57) now.delete(p);
    }
  }
  const decide=controller(board,weights);
  let growing=false,run=0,observedRun=0;
  let state={...initial,stall:0,score:0,growth:'unknown',pending:false,steps:0};
  let command,old=first,queued=initial.heading;
  function choose(){
    if(command) throw Error('Still waiting for the previous move');
    const {direction:requested}=decide(policyInput(board,state,queued,opts));
    const direction=opts.delay?queued:requested;
    command={direction,to:board.nb[state.cells.at(-1)*8+2*direction]};
    queued=requested;
    return requested;
  }
  function observe(values){
    if(!command) throw Error('No pending move');
    let {direction,to}=command;
    const now=read(values);
    const {cells,food,stall,steps,score}=state;
    if(opts.auto && opts.tolerance===18) suppressGlow(now,food);
    // A turn may be queued behind a committed straight step. Accept the
    // timing change only after the entire straight footprint matches.
    const straight=board.nb[cells.at(-1)*8+2*state.heading];
    const delayed=opts.auto&&!opts.delay&&direction!==state.heading&&now.has(straight)&&
      (!now.has(to)||to===food&&now.has(food))&&!cells.includes(straight);
    if(delayed){direction=state.heading;to=straight;}
    if(!now.has(to)) return false;
    if(now.size===old.size && [...old.keys()].every(p=>now.has(p))){
      // Food pulsing alone is not a step. If the footprint is identical
      // (e.g. entering the tail), require evidence at both ends of the move.
      const from=cells.at(-1);
      if(distance(old.get(to),now.get(to))<=opts.tolerance ||
         distance(old.get(from),now.get(from))<=opts.tolerance) return false;
    }
    const ate=to===food;
    let growth=state.growth;
    if(ate && growth==='unknown'){
      if(now.size===cells.length+2 || now.size===board.size && cells.length===board.size-1)
        growth='immediate';
      else if(now.size===cells.length+1) growth='delayed';
      else return false;
    }
    // Some games add a burst of segments over several ticks per meal.
    // Infer growth from the measured body count, never from score alone.
    const grows=now.size===cells.length+2 || (ate && cells.length===board.size-1 && now.size===board.size);
    if(grows&&!ate&&!growing) return false;
    const body=[...cells.slice(grows?0:1),to];
    const remaining=new Set(now.keys());
    for(const p of body) if(!remaining.delete(p)) return false;
    const full=body.length===board.size;
    if(remaining.size!==(full?0:1)) return false;
    const apple=full?-1:remaining.values().next().value;
    if(!ate && apple!==food) return false;
    if(ate && !full && opts.food && distance(now.get(apple).slice(0,3),opts.food)>opts.tolerance) return false;
    if(ate){growing=true;run=0;}
    if(grows) run++;
    if(!ate&&!grows&&growing){
      observedRun=run;
      growing=false;
    }
    const pending=growing&&(run<observedRun || growth==='delayed'&&run===0);
    if(delayed){opts.delay=true;opts.delayAt=steps;}
    state={cells:body,food:apple,heading:direction,stall:ate?0:stall+1,score:score+Number(ate),
           growth,pending,steps:steps+1};
    old=now;
    command=null;
    return true;
  }
  return {choose,observe,get state(){return state;}};
}
module.exports={inferGrid,samples,background,foreground,identify,tracker,policyInput,chain};
