'use strict';
// Passed to Playwright as a self-contained function. The only input from the
// game is the displayed canvas bitmap. Never access the game's JS objects.
function readPixels(canvas, request){
  let grid=request?.grid;
  const {width:w,height:h}=canvas;
  const data=canvas.getContext('2d').getImageData(0,0,w,h).data;
  if(!grid){
    let x0=w,y0=h,x1=0,y1=0;
    for(let y=0;y<h;y++) for(let x=0;x<w;x++){
      const i=4*(y*w+x);
      if(data[i+1]>180 && data[i+1]>data[i]+25 && data[i+2]<130){
        x0=Math.min(x0,x); y0=Math.min(y0,y); x1=Math.max(x1,x); y1=Math.max(y1,y);
      }
    }
    const width=x1-x0+1,height=y1-y0+1;
    const cell=width/17;
    if(cell<12 || Math.abs(height-15*cell)>2) throw Error('Expected the default 17 by 15 green board');
    grid={w,h,x0,y0,cell};
  }
  const {x0,y0,cell}=grid;
  if(w!==grid.w||h!==grid.h) throw Error('Canvas was resized');
  let eyes=0,sx=0,sy=0;
  const reds=new Uint16Array(255);
  for(let y=y0;y<y0+cell*15;y+=2) for(let x=x0;x<x0+cell*17;x+=2){
    const i=(w*y+x)*4,r=data[i],g=data[i+1],b=data[i+2];
    if(r>230 && g>230 && b>235){ sx+=x; sy+=y; eyes++; }
    if(r>190 && g<115 && b<100)
      reds[Math.floor((y-y0)/cell)*17+Math.floor((x-x0)/cell)]++;
  }
  const most=Math.max(...reds);
  // When eyelids close, measure the blue silhouette in a small patch
  // around the destination center. This cell was empty before the move.
  let blue=0;
  if(Number.isInteger(request?.to)){
    const cx=x0+cell*(request.to%17+.5),cy=y0+cell*(Math.floor(request.to/17)+.5);
    for(let dx=-2;dx<=2;dx++) for(let dy=-2;dy<=2;dy++){
      const i=4*(Math.floor(cy+dy*cell/20)*w+Math.floor(cx+dx*cell/20));
      if(data[i+2]>165 && data[i]<135 && data[i+1]<170) blue++;
    }
  }
  return {grid,eyes,x:eyes?(sx/eyes-x0)/cell-.5:null,y:eyes?(sy/eyes-y0)/cell-.5:null,
          apple:most>=3?reds.indexOf(most):-1,red:most,blue};
}

function matched(frame,from,dir,late){
  if(frame.eyes){
    const dx=frame.x-from%17,dy=frame.y-Math.floor(from/17);
    const progress=[-dy,dx,dy,-dx][dir],cross=dir%2?dy:dx;
    if(progress>=.45 && progress<=1.35 && Math.abs(cross)<=.45) return 'eyes';
    // Once the head has passed this cell the trailing body can still be
    // blue. A visible contradiction must win over silhouette evidence.
    if(progress>1.35 || progress<0 || Math.abs(cross)>.65) return null;
  }
  return late && frame.blue>=18 ? 'silhouette' : null;
}

// Times in ms. A stall can freeze both rendering and motion. A direct eye
// reading can re-lock the clock even after a pause. Color alone cannot.
function observe(frame,from,dir,lag,tail){
  const signal=matched(frame,from,dir,!tail && lag>=12 && lag<=55);
  if(signal!=='eyes') return signal;
  if(lag>80 && frame.eyes<12) return null;
  return signal;
}

function nextTick(frame,from,dir,expected,now){
  const lag=now-expected;
  if(lag>80){
    const dx=frame.x-from%17,dy=frame.y-Math.floor(from/17);
    const progress=[-dy,dx,dy,-dx][dir];
    return now+135*(1.55-progress);
  }
  return expected+135+Math.max(-4,Math.min(8,lag*.16));
}

module.exports={readPixels,matched,observe,nextTick};
