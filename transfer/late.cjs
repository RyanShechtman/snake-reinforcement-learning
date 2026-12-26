'use strict';
// Compare observation schedules with exactly the same openings. The branch
// evaluator integrates all six food ranks after reaching 249. No policy
// receives a seed, alternate continuation, or future observation.
const {play,board}=require('./benchmark.cjs');
const {adapter}=require('./adapter.cjs');
const {endings}=require('./experiment.cjs');
const assert=require('node:assert/strict');

// Development sweep only. These are the feature coefficients in the
// fill < .6 block of portable_game.js. The original weights stay intact.
function pace(weights){
  const trials=[
    [268,[0,.15,.4,.8,1.5,2.5,-.25,-.6,-1.2]], [270,[.7,-.7]],
    [259,[.5,-.5]], [267,[.35,-.35]], [277,[1,-1]],
    [276,[1,-1]], [271,[1,-1]]
  ];
  for(const [index,changes] of trials) for(const delta of changes){
    const w=weights.slice();
    w[index]+=delta;
    const policy=adapter(board,w,241);
    const steps=[];
    for(let seed=1980200;seed<1980296;seed++){
      const s=play(seed,'danger',policy,null,150);
      steps.push(s.cells?s.steps:null);
    }
    console.log(JSON.stringify({index,delta,steps}));
  }
}

function finish(seed,start,policy){
  if(!start.cells) return {score:start.score,steps:start.steps,stop:start.stop,wins:0};
  const three=play(seed,'danger',policy,start,249);
  const end=three.cells?play(seed,'danger',policy,three):three;
  const {score,steps,stop}=end;
  const wins=endings(seed,policy,three);
  if(stop==='filled') assert(wins>0);
  return {score,steps,stop,wins,at249:three.cells?three.steps:null};
}

function trial({weights,first,n,cuts}){
  const policies=cuts.map(cut=>adapter(board,weights,cut));
  assert.equal(cuts[0],241);
  assert(cuts.every(c=>Number.isInteger(c) && c>=241 && c<=252));
  for(let seed=first;seed<first+n;seed++){
    const start=play(seed,'danger',policies[0],null,241);
    const scores=policies.map(policy=>{
      const result=finish(seed,start,policy);
      if((seed-first)%50===0){
        const fresh=play(seed,'danger',policy);
        for(const field of ['score','steps','stop']) assert.equal(result[field],fresh[field]);
      }
      return result;
    });
    console.log(JSON.stringify({seed,at241:start.cells?start.steps:null,scores}));
  }
}

if(require.main===module){
  const os=require('node:os');
  os.setPriority(0,os.constants.priority.PRIORITY_LOW);
  const config=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
  if(config.pace) pace(config.weights);
  else trial(config);
}
module.exports={finish};
