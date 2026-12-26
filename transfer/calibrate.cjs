'use strict';
const {geometry}=require('../portable_game.js');
const {inferGrid,samples,foreground,background,identify,chain}=require('./pixels.cjs');

// Find long, repeated borders in a checkerboard or ruled grid. A header
// may add transitions, so count the longest uninterrupted run in each axis.
function lines(rgba,w,h,vertical){
  const span=vertical?w:h, across=vertical?h:w, stride=vertical?4:w*4;
  const peaks=[];
  for(let u=1;u<span;u++){
    let count=0;
    for(let v=0;v<across;v+=3){
      const i=4*(vertical?v*w+u:u*w+v);
      const j=i-stride;
      if(Math.abs(rgba[i]-rgba[j])>=4||Math.abs(rgba[i+1]-rgba[j+1])>=4||
         Math.abs(rgba[i+2]-rgba[j+2])>=4||Math.abs(rgba[i+3]-rgba[j+3])>=4) count++;
    }
    if(count*3>across*.48) peaks.push(u);
  }
  if(peaks.length>260) return null;
  const set=new Set(peaks);
  let best=null;
  // Allow a single pixel of rounding per line when the canvas is CSS-scaled.
  for(const start of peaks){
    if(start>span*.36) break;
    for(let i=peaks.length-1;i>=0;i--){
      const end=peaks[i];
      if(end-start<span*.55) break;
      for(let gaps=Math.min(64,Math.floor((end-start)/5));gaps>=5;gaps--){
        if(best&&gaps<best.quality) break;
        const step=(end-start)/gaps;
        let error=0;
        for(let k=1;k<gaps;k++){
          const p=Math.round(start+k*step);
          if(set.has(p)) continue;
          if(set.has(p-1)||set.has(p+1)) error++;
          else {error=Infinity;break;}
        }
        if(!Number.isFinite(error)) continue;
        let a=start,b=end;
        if(Math.abs(start-step)<=Math.max(1,step*.15)) a-=step;
        if(Math.abs(span-end-step)<=Math.max(1,step*.15)) b+=step;
        a=Math.max(0,Math.round(a));b=Math.min(span,Math.round(b));
        const n=Math.round((b-a)/step);
        if(n<6||n>64) continue;
        const quality=gaps-.01*error;
        if(!best||quality>best.quality) best={a,b,n,step,quality};
      }
    }
  }
  return best;
}

function calibrate(image,opts){
  const {width:w,height:h,data}=image;
  const candidates=[];
  const add=(crop,grid)=>{ if(grid) candidates.push({crop,grid}); };
  const full=[0,0,w,h];
  if(!opts.grid){
    const x=lines(data,w,h,true),y=lines(data,w,h,false);
    if(x&&y&&Math.abs(x.step-y.step)<=1)
      add([x.a,y.a,x.b-x.a,y.b-y.a],[x.n,y.n]);
    try{ add(full,inferGrid(data,w,h)); }catch{ /* try the board interior */ }
    // A flat margin may surround a board with no grid lines. Locate the
    // dominant background instead of treating the margin as playable.
    const hist=new Map();
    const pixels=new Uint32Array(data.buffer,data.byteOffset,w*h);
    let base,count=0;
    for(let i=0;i<pixels.length;i+=3){
      const p=pixels[i],n=(hist.get(p)||0)+1;
      hist.set(p,n);
      if(n>count){base=p;count=n;}
    }
    if(count*3>w*h*.45){
      let x0=w,y0=h,x1=-1,y1=-1;
      for(let i=0;i<pixels.length;i++) if(pixels[i]===base){
        const x=i%w,y=Math.floor(i/w);
        x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
      }
      const width=x1-x0+1,height=y1-y0+1;
      if(width<w||height<h){
        const region=subrect(image,[x0,y0,width,height]);
        try{ candidates.unshift({crop:[x0,y0,width,height],grid:inferGrid(region,width,height)}); }
        catch{ /* keep other candidates */ }
      }
    }
  }else add(full,opts.grid);
  for(const {crop,grid} of candidates){
    const colors=samples(subrect(image,crop),crop[2],crop[3],...grid);
    try{
      const shown=foreground(colors,background(colors,opts.tolerance),opts.tolerance);
      if(shown.size<2||shown.size>Math.min(64,colors.length*.3)) continue;
      // Reject spurious grids whose non-background tiles cannot form a chain.
      try{ identify(geometry(...grid,opts.wrap),shown,opts); }
      catch(e){ if(!e.message.startsWith('Ambiguous')) continue; }
      return {crop,grid,colors};
    }catch{ /* inconsistent colors */ }
  }
  // Some games paint a grayscale score beneath saturated sprites.
  // Isolate these before measuring pitch, then apply the same filter live.
  if(!opts.chroma){
    const filtered=Uint8Array.from(data);
    let colored=0;
    for(let i=0;i<filtered.length;i+=4){
      const r=data[i],g=data[i+1],b=data[i+2];
      if(Math.max(r,g,b)-Math.min(r,g,b)<55) filtered.fill(0,i,i+4);
      else colored++;
    }
    if(colored>=32&&colored<w*h*.15)
      return {...calibrate({data:filtered,width:w,height:h},{...opts,chroma:true}),chroma:true};
  }
  throw Error('No sparse board found. Check the opening frame, --grid and --crop.');
}

function subrect({data,width,height},[x,y,w,h]){
  if(w===width&&h===height) return data;
  const cropped=new Uint8Array(4*w*h);
  for(let row=0;row<h;row++){
    const i=((row+y)*width+x)*4;
    cropped.set(data.subarray(i,i+w*4),row*w*4);
  }
  return cropped;
}

// Resolve the food and the head using one naturally occurring movement.
// The only stationary singleton must be the apple. Trace back from the
// entering cell to the departing tail. Ambiguous/occluded frames abstain.
function motion(grid,previous,current,opts){
  const board=geometry(...grid,opts.wrap);
  const bg=background(previous,opts.tolerance);
  const old=foreground(previous,bg,opts.tolerance),now=foreground(current,bg,opts.tolerance);
  if(old.size!==now.size||old.size<2||old.size>64) return null;
  const added=[...now.keys()].filter(p=>!old.has(p));
  const gone=[...old.keys()].filter(p=>!now.has(p));
  if(added.length!==1||gone.length!==1) return null;
  const head=added[0],tail=gone[0],solutions=[];
  // With exactly two objects, a jump to the opposite edge in the same
  // row or column is direct evidence of wrapping, even at length one.
  if(opts.auto&&!opts.wrap&&!opts.fixedEdges&&old.size===2){
    const dx=Math.abs(board.col[tail]-board.col[head]);
    const dy=Math.abs(board.row[tail]-board.row[head]);
    if((dx===grid[0]-1&&dy===0)||(dy===grid[1]-1&&dx===0)){
      const wrapped=motion(grid,previous,current,{...opts,wrap:true});
      if(wrapped) opts.wrap=true;
      return wrapped;
    }
  }
  for(const p of now.keys()){
    if(!old.has(p)) continue;
    if(opts.food&&opts.food.some((v,i)=>Math.abs(v-now.get(p)[i])>opts.tolerance)) continue;
    const points=[...now.keys()].filter(q=>q!==p);
    const cells=chain(board,points);
    if(!cells) continue;
    if(cells[0]===head) cells.reverse();
    if(cells.at(-1)!==head) continue;
    const dirs=[0,1,2,3];
    if(!dirs.some(d=>board.nb[tail*8+d*2]===cells[0])) continue;
    const from=cells.at(-2)??tail;
    const heading=dirs.find(d=>board.nb[from*8+2*d]===head);
    if(heading===undefined||opts.heading!=null&&heading!==opts.heading) continue;
    solutions.push({cells,heading,food:p});
  }
  return solutions.length===1?solutions[0]:null;
}

async function opening(read,opts){
  const {grid,colors}=await read();
  const board=geometry(...grid,opts.wrap);
  const visible=foreground(colors,background(colors,opts.tolerance),opts.tolerance);
  let first,reason;
  try{ first=identify(board,visible,opts); }
  catch(e){reason=e;}
  // Wait briefly for motion if orientation or object roles are uncertain.
  if(first&&first.cells.length>1) return {grid,colors,initial:first,method:'shape'};
  const until=Date.now()+Math.min(opts.timeout,450);
  let prior=colors;
  while(Date.now()<until){
    await new Promise(resolve=>setTimeout(resolve,10));
    const frame=await read();
    const initial=motion(grid,prior,frame.colors,opts);
    if(initial) return {...frame,initial,method:'motion'};
    prior=frame.colors;
  }
  if(first) return {grid,colors,initial:first,method:'hint'};
  // Stationary single-cell games are underdetermined. Opt-in auto mode
  // uses the common red apple convention only with strong color contrast.
  const red=[...visible].filter(([,c])=>c[0]-Math.max(c[1],c[2])>80);
  if(!opts.food && visible.size===2 && red.length===1){
    const initial=identify(board,visible,{...opts,food:red[0][1].slice(0,3)});
    return {grid,colors,initial,method:'red prior'};
  }
  if(!opts.food && visible.size===2){
    // An unmoving singleton at the board center is a common spawn.
    // Require a clear gap and confirm its movement on the very first key.
    const radius=p=>Math.max(Math.abs((board.col[p]+.5)/grid[0]-.5),
                             Math.abs((board.row[p]+.5)/grid[1]-.5));
    const [head,food]=[...visible.keys()].sort((a,b)=>radius(a)-radius(b));
    if(radius(head)<=.08 && radius(food)>=.22)
      return {grid,colors,initial:{cells:[head],food,heading:opts.heading??1},method:'center prior'};
  }
  throw reason;
}
module.exports={lines,calibrate,subrect,motion,opening};
