'use strict';
const assert=require('node:assert/strict');
const {geometry}=require('../portable_game.js');
const {tracker}=require('./pixels.cjs');

// The saved trace contains cell observations, not screenshots. Recreate its
// occupancy using arbitrary colors, then independently recompute the commands.
function verify(log,config){
  assert.equal(log.sha256,config.sha256);
  assert.equal(log.grid.length,2);
  assert(log.grid.every(n=>Number.isInteger(n)&&n>=6&&n<=64));
  const board=geometry(...log.grid,log.wrap);
  const {cells,food,heading}=log.initial;
  const bg=[0,0,0,255],body=[0,150,0,255],head=[0,220,0,255],fruit=[255,0,0,255];
  function paint(cells,food){
    const colors=Array(board.size).fill(bg);
    for(const p of cells) colors[p]=body;
    colors[cells.at(-1)]=head;
    if(food!==-1) colors[food]=fruit;
    return colors;
  }
  const opts={auto:!!log.auto,wrap:log.wrap,strictTail:log.strictTail,delay:log.delay,heading,legacyMeal:!log.version,
              tolerance:18,food:fruit.slice(0,3)};
  const agent=tracker(log.grid,paint(cells,food),opts,config.weights);
  assert.deepEqual(agent.state,log.initial);
  let last=-1;
  for(const [direction,p,apple,len,ms] of log.moves){
    const before=agent.state;
    const step='Move '+(before.steps+1);
    assert(Number.isInteger(ms)&&ms>last,step);
    last=ms;
    assert.equal(agent.choose(),direction,step);
    assert(Number.isInteger(p)&&p>=0&&p<board.size,step);
    assert(len===before.cells.length||len===before.cells.length+1,step);
    const cells=[...before.cells.slice(len===before.cells.length?1:0),p];
    assert.equal(new Set(cells).size,len,step);
    assert(len===board.size ? apple===-1 :
      Number.isInteger(apple)&&apple>=0&&apple<board.size&&!cells.includes(apple),step);
    assert(agent.observe(paint(cells,apple)),step);
    assert.deepEqual(agent.state.cells,cells,step);
    assert.equal(agent.state.food,apple,step);
  }
  const {score,steps,growth}=agent.state;
  assert.equal(opts.delayAt,log.delayAt);
  assert.equal(score,log.score);
  if(steps) assert.equal(growth,log.growth);
  if(log.stop==='tracking_lost') assert.equal(agent.choose(),log.unconfirmed);
  else if(log.stop==='filled') assert.equal(agent.state.cells.length,board.size);
  else if(log.stop==='stall_limit') assert.equal(agent.state.stall,board.size);
  else if(log.stop==='target'){
    assert(score>0&&agent.state.stall===0);
    if(log.target!==undefined) assert.equal(score,log.target);
  }else{
    assert.equal(log.stop,'move_limit');
    assert.equal(steps,log.maxMoves);
  }
  return {score,steps,growth,stop:log.stop};
}
module.exports={verify};
if(require.main===module){
  const config=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
  console.log('Verified',verify(config.log,config));
}
