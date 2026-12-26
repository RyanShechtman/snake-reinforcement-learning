'use strict';
const assert=require('node:assert/strict');
const {startGame}=require('@pedro-l9/functional-snake');
const {keys,delayed}=require('./engines.cjs');
const {play}=require('./run_engines.cjs');
const {geometry,makePlayer}=require('../portable_game.js');
const {weights}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const model={neural:true,weights};
const wrap=geometry(16,12,true);
const policy=makePlayer(wrap,model,true);
assert.equal(wrap.nb[0],176);
assert.equal(wrap.nb[6],15);
assert.equal(wrap.nb[7],191);
assert.equal(policy([0],15,0,{heading:0}),1);
assert.equal(policy([15,0],1,0,{heading:1}),0);
assert.throws(()=>policy([0],1,0),/Missing heading/);
assert.throws(()=>policy([15,0],1,0,{heading:3}),/Inconsistent heading/);
assert.throws(()=>policy([0,191],1,0),/Disconnected/);

// Replay a complete game through the package's public API, including its
// one-tick input queue. The first tick is stationary, the last drains it.
const job={width:15,height:15,seed:1,target:224};
let next=startGame({cols:15,rows:15},job.seed);
let frames=0;
const full=play({...job,engine:'functional'},weights,(obs,dir)=>{
  const [frame,advance]=next(dir===null?[]:[keys[dir]]);
  next=advance;
  assert.equal(frame.score,obs.score);
  assert.equal(frame.hasSnakeCrashed,obs.crashed);
  assert.equal(frame.apple.y*15+frame.apple.x,obs.food);
  assert.deepEqual(frame.snake.map(p=>15*p.y+p.x).reverse(),obs.cells);
  frames++;
});
assert.equal(full.stop,'filled');
assert.equal(frames,full.steps+1);
assert(full.crossings>0);

const original=Math.random;
assert(delayed(15,15,24).observe().invalid);
let pending=0;
const bounded=play({...job,engine:'delayed'},weights,obs=>{
  assert.equal(Math.random,original);
  assert.equal(obs.cells.length,1+obs.score-Number(obs.tailBlocked));
  pending+=Number(obs.tailBlocked);
});
assert.equal(bounded.stop,'target');
assert.equal(pending,bounded.score);
assert.equal(bounded.crossings,0);
assert.equal(Math.random,original);
console.log('Matched',frames,'public frames and checked',pending,'delayed growth events.');
