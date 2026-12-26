// Store the shared pre-endgame policy just once in the offline bundle.
const board = geometry(15);
const old8 = weights[0], base = old8.slice(0,6250), new12 = base.concat(weights[1]);
const models = {base, old8, new12, new8:new12.slice(0,-1).concat(8)};
const players = Object.fromEntries(Object.entries(models).map(([name,w])=>
  [name,makePlayer(board,{name,neural:true,weights:w})]));
const comparisons = {
  current:{ids:['old8','new12'],names:['Previous policy','Current policy'],seeds:[1650387,1650086]},
  window:{ids:['new8','new12'],names:['Start at 214','Start at 210'],seeds:[1800038,1800031]},
  original:{ids:['base','old8'],names:['Base policy','Endgame policy'],seeds:[1240438,1500191]}
};

function simulate(game,seed,order){
  // A rolling snake is a slice of its head history. Store one cell per move.
  const start = Math.floor(board.n/2)*(board.n+1)-2;
  const path = [start-2,start-1], frames=[];
  const summary = game(seed,order,(head,len,food,action)=>{
    if(head!==null) path.push(head);
    frames.push({end:path.length,len,food,action});
  });
  return {summary,frames,path};
}

function comparePolicies(seed,comparison='current'){
  if(comparison==='engines') return replayEngines();
  if(comparison==='long') return replayTransfer(longRun);
  if(comparison==='transfer') return replayTransfer();
  const order=draws(seed,board.size);
  const games=comparisons[comparison].ids.map(id=>simulate(players[id],seed,order));
  const split=games[0].frames.findIndex((f,i)=>f.action!==games[1].frames[i]?.action);
  return {games,split,last:Math.max(...games.map(g=>g.summary.steps))};
}

function replayEngines(){
  const crossings=[],growth=[];
  const games=engineFrames.map((rows,index)=>{
    const wrap=index===0,grid=geometry(15,15,wrap),decide=controller(grid,new12);
    const path=[],frames=[];
    let heading=1,stall=0;
    rows.forEach(([head,food,len,score,direction],step)=>{
      const last=frames.at(-1),prior=path.at(-1);
      const ate=last && head===last.food;
      const tailBlocked=!wrap && !!ate;
      if(step){
        if(grid.nb[prior*8+heading*2]!==head || score!==last.score+Number(ate) ||
           (!ate&&food!==last.food)) throw Error('Unexpected engine transition');
        if(Math.abs(grid.col[head]-grid.col[prior])+Math.abs(grid.row[head]-grid.row[prior])>1)
          crossings.push(step);
        if(tailBlocked) growth.push(step);
        stall=ate?0:stall+1;
      }
      if(len!==score+1-Number(tailBlocked)) throw Error('Unexpected growth');
      path.push(head);
      frames.push({end:path.length,len,score,heading,food:len===grid.size?-1:food});
      if(step===rows.length-1){
        if(score!==224||direction!==null) throw Error('Incomplete engine recording');
        return;
      }
      const choice=decide({cells:path.slice(-len),food,heading,stall,tailBlocked});
      if(choice.direction!==direction) throw Error('Policy mismatch at move '+step);
      heading=direction;
    });
    return {frames,path,wrap,summary:{steps:frames.length-1,outcome:wrap?'filled':'target'}};
  });
  return {games,crossings,growth,last:Math.max(...games.map(g=>g.summary.steps))};
}

// Reconstruct the body from confirmed moves. Recompute each decision before
// showing it so a mismatched log or checkpoint can't produce a valid replay.
function replayTransfer(run=null){
  const grid=geometry(17,15);
  const decide=adapter(grid,new12,run?.until??0);
  const original=makePlayer(grid,{neural:true,weights:new12},true,!!run);
  const moves=run?.moves??observations;
  const path=[120,121,122], frames=[], meals=[0], tailChoices=[];
  let food=moves[0][1],dir=1,len=3,stall=0,previous=-1;
  frames.push({end:3,len,food,seen:[300,700],ms:0});
  for(const [from,target,action,heading,apple,ms,x,y,blue] of moves){
    const cells=path.slice(-len);
    const choice=decide(cells,food,stall,previous);
    const alternate=original(cells,food,stall);
    if(choice!==alternate){
      const altDir=(dir+[0,3,1][alternate])%4;
      if(run || grid.nb[from*8+altDir*2]===cells[0]){
        tailChoices.push(frames.length-1);
        frames.at(-1).tail={index:tailChoices.length,cell:run?previous:cells[0],alternate,choice};
      }
    }
    dir=(dir+[0,3,1][choice])%4;
    if(from!==path.at(-1)||target!==food||choice!==action||dir!==heading)
      throw Error('Transfer log mismatch at move '+frames.length);
    const to=grid.nb[from*8+dir*2];
    if(to===grid.size || cells.includes(to) || (to!==food && apple!==food))
      throw Error('Invalid recorded movement');
    if(x===null && !(blue>=18 && blue<=25)) throw Error('Missing observation');
    path.push(to);
    if(to===food){
      meals.push(frames.length);
      if(to===previous) previous=-1;
      len++; stall=0; food=apple;
    }else{
      previous=cells[0];
      stall++;
    }
    frames.push({end:path.length,len,food,action,heading,seen:x===null?null:[x,y],ms});
  }
  if(run && run.score!==len-3) throw Error('Wrong recorded score');
  const last=frames.length-1;
  const game={path,frames,recorded:true,summary:{steps:last,outcome:run?.stop??'target'}};
  return {games:[{...game,tracking:true},game],last,meals,tailChoices,long:!!run};
}

function draw(canvas,game,t){
  const frame=game.frames[Math.min(t,game.summary.steps)], path=game.path;
  const ctx=canvas.getContext('2d');
  const recorded=game.recorded;
  const cols=recorded?17:15, rows=15;
  const side=canvas.width,cell=side/cols;
  const x=p=>p%cols+.5, y=p=>Math.floor(p/cols)+.5;
  const ink=getComputedStyle(canvas).getPropertyValue('--snake').trim();
  ctx.setTransform(cell,0,0,cell,0,0);
  ctx.clearRect(0,0,cols,rows);
  ctx.beginPath();
  for(let i=1;i<rows;i++){ctx.moveTo(0,i); ctx.lineTo(cols,i);}
  for(let i=1;i<cols;i++){ctx.moveTo(i,0); ctx.lineTo(i,rows);}
  ctx.lineWidth=.023; ctx.strokeStyle='#414959'; ctx.stroke();
  function circle(cx,cy,r,color){
    ctx.beginPath(); ctx.arc(cx,cy,r,0,2*Math.PI);
    ctx.fillStyle=color; ctx.fill();
  }
  if(game.tracking){
    // These are the measured eye centroids, not the snapped cell centers.
    for(let j=Math.max(1,t-95);j<=t;j++){
      if(!game.frames[j].seen) continue;
      const [px,py]=game.frames[j].seen;
      ctx.globalAlpha=1-(t-j)/110;
      circle(.5+px/100,.5+py/100,.155,ink);
    }
    ctx.globalAlpha=1;
    if(frame.seen){
      const [px,py]=frame.seen.map(v=>.5+v/100);
      circle(px,py,.39,ink);
      circle(px,py,.19,'white');
    }else{
      // A blue patch confirms occupancy but does not locate the eyes.
      const p=path[frame.end-1];
      ctx.strokeStyle=ink; ctx.lineWidth=.11;
      ctx.strokeRect(x(p)-.32,y(p)-.32,.64,.64);
    }
  }else{
    const end=frame.end-1, start=frame.end-frame.len;
    ctx.beginPath();
    ctx.moveTo(x(path[start]),y(path[start]));
    if(game.wrap){
      // Split the stroke at both borders instead of drawing across the grid.
      for(let i=start+1;i<=end;i++){
        const p=path[i-1],q=path[i],dx=x(q)-x(p),dy=y(q)-y(p);
        if(Math.abs(dx)>1||Math.abs(dy)>1){
          const a=Math.sign(dx)*.5,b=Math.sign(dy)*.5;
          ctx.lineTo(x(p)-a,y(p)-b);
          ctx.moveTo(x(q)+a,y(q)+b);
        }
        ctx.lineTo(x(q),y(q));
      }
    }else for(let i=start+1;i<end;i++){
      const p=path[i],q=path[i+1];
      ctx.arcTo(x(p),y(p),x(q),y(q),.36);
    }
    const head=path[end],neck=path[end-1];
    const hx=x(head),hy=y(head);
    const dx=frame.score===undefined?hx-x(neck):[0,1,0,-1][frame.heading];
    const dy=frame.score===undefined?hy-y(neck):[-1,0,1,0][frame.heading];
    ctx.lineTo(hx,hy); ctx.lineCap='round'; ctx.lineJoin='round';
    ctx.strokeStyle=ink; ctx.lineWidth=.56; ctx.stroke();
    circle(hx,hy,.44,ink);
    for(const sign of [-1,1]){
      const ex=hx+dx*.08+sign*dy*.202,ey=hy+dy*.08-sign*dx*.202;
      circle(ex,ey,.175,'#fff');
      circle(ex+dx*.036,ey+dy*.036,.099,'#0b0f20');
    }
  }
  if(frame.food>=0) circle(x(frame.food),y(frame.food),.28,'#ff8076');
  if(frame.tail){
    const p=frame.tail.cell;
    ctx.beginPath(); ctx.arc(x(p),y(p),.47,0,2*Math.PI);
    ctx.strokeStyle='#ffd060'; ctx.lineWidth=.1; ctx.stroke();
  }
  const panel=canvas.closest('figure');
  panel.querySelector('.score').textContent=frame.score!==undefined?frame.score+' / 224':
    game.tracking?(frame.ms/1000).toFixed(1)+' s':
    (frame.len-3)+(recorded?' apples':' / 222');
  const outcome={filled:'Full board',win:'Win',collision:'Collision',timeout:'Timeout',target:'Target reached'}[game.summary.outcome];
  const result=!recorded&&t>=game.summary.steps?outcome+' · '+game.summary.steps+' moves':'';
  panel.querySelector('.result').textContent=result;
  canvas.setAttribute('aria-label',panel.querySelector('.name').textContent+', '+
    (frame.score??(frame.len-3))+' apples. '+result);
}

function mount(){
  const $=id=>document.getElementById(id);
  const canvases=document.querySelectorAll('canvas');
  const seek=$('seek'),play=$('play'),seed=$('seed'),speed=$('speed');
  const mode=$('comparison');
  let replay,step=0,running=false,clock=0,remainder=0,raf=0;
  function paint(t){
    step=Math.max(0,Math.min(t,replay.last));
    if(step===replay.last) pause();
    canvases.forEach((c,i)=>draw(c,replay.games[i],step));
    if(replay.crossings){
      $('caption').textContent=replay.crossings.includes(step)?'Left · crossed edge':'Frozen policy';
      $('detail').textContent=step===replay.last?'225 cells occupied vs 224':
        replay.growth.includes(step)?'Right · tail stays next move':'Same seed · different food sequences';
      $('split').disabled=step>=replay.growth.at(-1);
      $('regression').disabled=step>=replay.crossings.at(-1);
    }
    if(replay.meals){
      const f=replay.games[1].frames[step];
      const labels=['Straight','Left','Right'];
      const stop=replay.games[1].summary.outcome;
      $('caption').textContent=f.tail?(replay.long?'Change ':'Tail ')+f.tail.index+'/'+replay.tailChoices.length:
        f.seen?'Model decision':'Blue patch';
      $('detail').textContent=f.tail?'Next · '+(replay.long?'Old ':'Sim ')+labels[f.tail.alternate]+' / Live '+labels[f.tail.choice]:
        step===replay.last?(stop==='target'?(f.len-3)+'-apple target reached':'Last confirmed move'):
        step===0?'Initial observation':
        labels[f.action]+' · Heading '+['north','east','south','west'][f.heading];
      $('split').disabled=step>=replay.meals.at(-1);
    }
    $('count').textContent='Move '+step+' / '+replay.last;
    seek.value=step;
    document.querySelector('.progress').style.width=(100*step/replay.last)+'%';
    $('next').disabled=$('finish').disabled=step===replay.last;
    $('back').disabled=step===0;
  }
  function playIcon(){
    const label=running?'Pause':step===replay.last?'Replay':'Play';
    play.setAttribute('aria-label',label);
    play.title=label+' (Space)';
    play.querySelector('path').setAttribute('d',running?'M5 3h5v18H5zM14 3h5v18h-5z':'M5 2L22 12L5 22z');
  }
  function pause(){
    running=false; cancelAnimationFrame(raf); playIcon();
  }
  function jump(t){paint(t);pause();}
  function tick(now){
    remainder+=Math.min(150,now-clock)*Number(speed.value)/1000;
    clock=now;
    const moves=Math.floor(remainder);
    remainder-=moves;
    if(moves) paint(step+moves);
    if(running) raf=requestAnimationFrame(tick);
  }
  function toggle(){
    if(running) return pause();
    if(step===replay.last) paint(0);
    running=true; clock=performance.now(); remainder=0;
    playIcon(); raf=requestAnimationFrame(tick);
  }
  function loadGame(initial=false){
    const value=Number(seed.value);
    if(!/^\d{1,10}$/.test(seed.value)||value>=2**32){
      seed.setCustomValidity('Enter a whole number from 0 to 4294967295.');
      seed.reportValidity(); return;
    }
    seed.value=String(value);
    document.querySelectorAll('.name').forEach((el,i)=>el.textContent=comparisons[mode.value].names[i]);
    replay=comparePolicies(value,mode.value);
    const {last,split}=replay;
    const actions=['Straight','Left','Right'];
    $('detail').textContent=split<0?'Identical moves throughout':
      'Move '+(split+1)+' · '+(replay.games[0].frames[split].len-3)+' apples · '+
      replay.games.map(g=>actions[g.frames[split].action]).join(' vs ');
    seek.max=last;
    $('mark').hidden=$('split').disabled=split===-1;
    $('split').textContent=split===-1?'No split':'First split';
    $('split').title=split===-1?'Both policies made the same moves':'First different move · '+(split+1);
    $('mark').style.left=(100*(split+1)/last)+'%';
    // At the split the two new head positions reveal the different moves.
    jump(initial&&split>=0?split+1:0);
    if(!initial&&!matchMedia('(prefers-reduced-motion: reduce)').matches) toggle();
  }
  $('form').onsubmit=e=>{e.preventDefault();loadGame();};
  function example(i){
    if(mode.value==='engines'){
      jump(i===0?0:replay.crossings.find(t=>t>step)); return;
    }
    if(mode.value==='transfer'||mode.value==='long'){
      jump(i===0?0:(replay.tailChoices.find(t=>t>step)??replay.tailChoices[0])); return;
    }
    seed.value=String(comparisons[mode.value].seeds[i]);
    seed.setCustomValidity(''); loadGame(true);
  }
  function selectMode(){
    const long=mode.value==='long',recorded=mode.value==='transfer'||long;
    const engines=mode.value==='engines';
    $('form').hidden=recorded||engines;
    $('recording').hidden=!recorded&&!engines;
    $('recording').textContent=engines?'Seed 2100000 · 15 × 15':'Recorded in Chrome · 17 × 15';
    $('recovery').textContent=recorded||engines?'From start':'Recovered win';
    $('regression').textContent=long?'Next change':recorded?'Next tail choice':'Lost win';
    $('regression').disabled=false;
    $('regression').title=recorded?'Compare the two inputs before the next tail decision':'';
    $('caption').textContent=recorded?'Model decision':'First split';
    for(const c of canvases){
      c.width=recorded?1360:1200;
      c.style.aspectRatio=recorded?'17/15':'1';
    }
    if(engines){
      replay=replayEngines();
      seek.max=replay.last;
      $('mark').hidden=true;
      $('regression').textContent='Next wrap';
      $('regression').title='Jump to the next edge crossing on the left';
      $('split').textContent='Next meal';
      $('split').title='Jump to the next apple on the right, before growth';
      document.querySelectorAll('.name').forEach((el,i)=>el.textContent=i?'Delayed growth':'Wraparound');
      jump(replay.crossings.find(t=>t>=1200));
      return;
    }
    if(!recorded){example(0);return;}
    replay=replayTransfer(long?longRun:null);
    $('regression').disabled=!replay.tailChoices.length;
    if(long) $('regression').title='Compare original and adjusted tail inputs at the next changed action';
    document.querySelectorAll('.name').forEach((el,i)=>el.textContent=i?'Inferred body':'Eye tracking');
    seek.max=replay.last;
    $('mark').hidden=true;
    $('split').textContent='Next apple';
    $('split').title='Jump to the next recorded apple';
    jump(long?replay.meals[Math.max(0,replay.meals.length-6)]:(replay.tailChoices[0]??0));
  }
  mode.onchange=selectMode;
  $('recovery').onclick=()=>example(0);
  $('regression').onclick=()=>example(1);
  seed.oninput=()=>seed.setCustomValidity('');
  $('random').onclick=()=>{
    seed.value=String(Math.floor(Math.random()*2**32));
    seed.setCustomValidity(''); loadGame();
  };
  play.onclick=toggle;
  seek.oninput=()=>jump(Number(seek.value));
  $('split').onclick=()=>jump(replay.growth?replay.growth.find(t=>t>step):
    replay.meals?replay.meals.find(t=>t>step):replay.split+1);
  $('finish').onclick=()=>jump(replay.last);
  $('back').onclick=()=>jump(step-1);
  $('next').onclick=()=>jump(step+1);
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.metaKey||e.ctrlKey||e.target.matches('input,select')) return;
    if(e.key===' ' && !e.target.matches('button')) toggle();
    else if(e.key==='ArrowRight') jump(step+1);
    else if(e.key==='ArrowLeft') jump(step-1);
    else return;
    e.preventDefault();
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden) pause();});
  if(location.hash==='#transfer') mode.value='transfer';
  if(location.hash==='#long') mode.value='long';
  if(location.hash==='#engines') mode.value='engines';
  selectMode();
}

if(typeof document!=='undefined') mount();
