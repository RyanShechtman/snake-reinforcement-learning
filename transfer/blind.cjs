'use strict';
// Controlled transfer to new dimensions, renderers and seeds. Only the test
// harness sees the engine or ground truth. The model joins a moving game.
const {calibrate,subrect,motion}=require('./calibrate.cjs');
const {tracker,samples}=require('./pixels.cjs');
const engines=require('./engines.cjs');
const fs=require('node:fs');
const {weights,fixedEdges=false,first=2310000}=JSON.parse(fs.readFileSync(0,'utf8'));

function renderer(cols,rows,seed){
  const step=[9,11,14,17][seed%4];
  const padding=seed%3===0?4:0;
  const width=cols*step+2*padding,height=rows*step+2*padding;
  const image=new Uint32Array(width*height).fill(0xff999999);
  const dark=seed%2===0;
  const bg=dark?0xff101527:0xffeeeadd;
  const hue=(seed*137)%360;
  const tint=angle=>{
    const f=i=>Math.round(126+105*Math.cos((angle+120*i)*Math.PI/180));
    return (0xff000000 | f(0) | f(1)<<8 | f(2)<<16)>>>0;
  };
  const tile=(p,color,pad=0)=>{
    const x=padding+p%cols*step,y=padding+Math.floor(p/cols)*step;
    for(let r=y+pad;r<y+step-pad;r++) image.fill(color,r*width+x+pad,r*width+x+step-pad);
  };
  for(let p=0;p<cols*rows;p++) tile(p,bg);
  const blank=image.slice();
  return ({cells,food})=>{
    image.set(blank);
    cells.forEach(p=>tile(p,tint(hue),seed%2));
    tile(cells.at(-1),tint(hue+42),seed%2);
    tile(food,tint(hue+183),seed%2);
    return {width,height,data:new Uint8Array(image.buffer)};
  };
}

function trial(engine,w,h,seed){
  const game=engines[engine](w,h,seed);
  const paint=renderer(w,h,seed);
  const row={engine,w,h,seed,steps:0,score:0};
  const finish=stop=>({...row,stop});
  const initial=game.observe();
  if(initial.invalid) return finish('invalid_reset');
  // Opening and its first automatic eastward tick are outside agent control.
  // Keep even trials that end before the first decision in the report.
  let opening;
  const opts={auto:true,tolerance:18,fixedEdges};
  try{ opening=calibrate(paint(initial),opts); }
  catch{ return finish('grid_unresolved'); }
  const {grid,crop,colors}=opening;
  function read(frame){
    const data=subrect(paint(frame),crop);
    return samples(data,crop[2],crop[3],...grid);
  }
  game.step(1);
  let actual=game.observe();
  if(actual.crashed) return finish('opening_collision');
  const second=read(actual);
  const observed=motion(grid,colors,second,opts);
  if(!observed) return finish('ambiguous');
  const player=tracker(grid,second,opts,weights,observed);
  for(;;){
    const {cells,food,score,stall}=player.state;
    if(grid[0]!==w||grid[1]!==h||food!==actual.food||score!==actual.score||
       cells.length!==actual.cells.length||cells.some((p,i)=>p!==actual.cells[i]))
      return finish('mismatch');
    row.score=score;
    if(score===10) return finish('target');
    if(stall>=w*h) return finish('stalled');
    game.step(player.choose());
    actual=game.observe();
    if(actual.crashed) return finish('collision');
    if(!player.observe(read(actual))) return finish('lost');
    row.steps++;
  }
}

const rows=[];
for(const engine of ['functional','delayed'])
  for(const [w,h] of [[11,8],[12,13],[19,16],[23,17]])
    for(let seed=first;seed<first+20;seed++) rows.push(trial(engine,w,h,seed));
console.log(JSON.stringify(rows));
