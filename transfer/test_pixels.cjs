'use strict';
const fs=require('node:fs');
const assert=require('node:assert/strict');
const engines=require('./engines.cjs');
const {inferGrid,samples,tracker,policyInput}=require('./pixels.cjs');
const {geometry}=require('../portable_game.js');
const {controller}=require('./adapter.cjs');
const {verify}=require('./verify_pixels.cjs');
const config=JSON.parse(fs.readFileSync(0,'utf8'));
const {weights}=config;

// The measured snake in screen07 was about to eat at the west wall.
// The queued command was already irrevocable when choosing the next turn.
const wall=geometry(32,16);
const obs={cells:[356,388,420,419,418,417],heading:3,food:416,stall:6,growth:'delayed'};
const atMeal=policyInput(wall,obs,3,{delay:true});
assert.equal(atMeal.food,null);
assert.equal(atMeal.cells.at(-1),416);
assert([0,2].includes(controller(wall,weights)(atMeal).direction));
assert.equal(controller(wall,weights)(policyInput(wall,obs,3,{delay:true,legacyMeal:true})).direction,3);

for(const [name,steps,score] of [['tiles03',194,10],['screen06',73,5],
                                ['tiles05',168,10],['screen08',200,10]]){
  const log=JSON.parse(fs.readFileSync('transfer/runs/'+name+'.json','utf8'));
  assert.deepEqual(verify(log,config),{score,steps,growth:'delayed',stop:'target'});
  log.moves[5][0]=(log.moves[5][0]+1)%4;
  assert.throws(()=>verify(log,config),/Move 6/);
}

// The fixture sees engine state only to paint raw RGBA and check accuracy.
// No private coordinates or game object enter the tracker.
function renderer(cols,rows,seed){
  const step=[8,10,12,16][seed%4],w=cols*step,h=rows*step;
  const pixels=new Uint32Array(w*h);
  const tile=(p,color,pad=0)=>{
    const x=p%cols*step,y=Math.floor(p/cols)*step;
    for(let r=y+pad;r<y+step-pad;r++) pixels.fill(color,r*w+x+pad,r*w+x+step-pad);
  };
  const dark=seed%3!==0;
  const base=dark?0xff141112:0xfff7f3f0;
  const alternate=dark?0xff332929:0xffcccccc;
  for(let p=0;p<cols*rows;p++)
    tile(p,seed%2&&(p%cols+Math.floor(p/cols))%2?alternate:base);
  const empty=pixels.slice();
  const apple=seed%3?0xff4561fa:0xff923607;
  const food=[apple&255,(apple>>8)&255,(apple>>16)&255];
  function paint({cells,food}){
    pixels.set(empty);
    for(const p of cells) tile(p,dark?0xff82d848:0xff254983,seed%2);
    tile(cells.at(-1),dark?0xff69ffaa:0xff042712,seed%2);
    tile(food,apple,seed%2);
    return new Uint8Array(pixels.buffer);
  }
  return {paint,food,w,h};
}

const results={trials:0,invalid:0,targets:0,collisions:0,stalls:0,moves:0};
for(const [cols,rows] of [[9,9],[10,8],[13,11],[14,14],[18,12],[21,15]]){
  for(const name of ['functional','delayed']) for(let seed=2200000;seed<2200008;seed++){
    results.trials++;
    const game=engines[name](cols,rows,seed);
    let frame=game.observe();
    if(frame.invalid){results.invalid++;continue;}
    const {paint,w,h,food}=renderer(cols,rows,seed);
    const pixels=paint(frame);
    const grid=inferGrid(pixels,w,h);
    assert.deepEqual(grid,[cols,rows]);
    const colors=samples(pixels,w,h,...grid);
    const opts={food,tolerance:18,wrap:name==='functional'};
    assert.throws(()=>tracker(grid,colors,{...opts,food:null},weights),/Ambiguous food/);
    const agent=tracker(grid,colors,opts,weights);
    let previous=colors;
    while(true){
      assert.deepEqual(agent.state.cells,frame.cells);
      assert.equal(agent.state.food,frame.food);
      assert.equal(agent.state.score,frame.score);
      if(frame.score===10){results.targets++;break;}
      if(agent.state.stall>=cols*rows){results.stalls++;break;}
      const d=agent.choose();
      assert(!agent.observe(previous),'Accepted a duplicate frame');
      game.step(d);
      frame=game.observe();
      if(frame.crashed){results.collisions++;break;}
      previous=samples(paint(frame),w,h,...grid);
      assert(agent.observe(previous),JSON.stringify({cols,rows,name,seed,step:agent.state.steps}));
      results.moves++;
    }
  }
}
assert.equal(results.targets+results.stalls+results.invalid+results.collisions,results.trials);
console.log(JSON.stringify(results));
