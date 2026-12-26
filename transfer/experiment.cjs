'use strict';
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {makePlayer}=require('../portable_game.js');
const {board,play}=require('./benchmark.cjs');
const {examples,tree,teach}=require('./teacher.cjs');
const {student}=require('./student.cjs');

function openings(base,first,n){
  return Array.from({length:n},(_,i)=>{
    const seed=first+i;
    return {seed,state:play(seed,'danger',base,null,248)};
  });
}

function empty(cells){
  const occupied=new Set(cells);
  const out=[];
  for(let p=0;p<255;p++) if(!occupied.has(p)) out.push(p);
  return out;
}

// Integrate the last three draws exactly. Each placement is made only after
// the preceding apple has been eaten. The policy sees one apple at a time.
function endings(seed,policy,three,trace=null){
  if(!three.cells) return 0;
  let wins=0;
  for(const food of empty(three.cells)){
    const two=play(seed,'danger',policy,{...three,food},250);
    if(!two.cells){
      if(trace) trace.push({food,second:null,score:two.score,stop:two.stop});
      continue;
    }
    for(const second of empty(two.cells)){
      const end=play(seed,'danger',policy,{...two,food:second});
      if(trace) trace.push({food,second,score:end.score,stop:end.stop});
      if(end.stop==='filled'){
        assert.equal(food%2,0);
        assert.equal(second%2,1);
        wins++;
      }
    }
  }
  assert(wins<=2);
  return wins;
}

function evaluate(seed,state,policy){
  if(!state.cells) return {score:state.score,steps:state.steps,stop:state.stop,wins:0};
  const three=play(seed,'danger',policy,state,249);
  const r=three.cells?play(seed,'danger',policy,three):three;
  const wins=endings(seed,policy,three);
  if(r.stop==='filled') assert(wins>0);
  return {score:r.score,steps:r.steps,stop:r.stop,wins};
}

// Post-hoc diagnosis. Hold the parent's prefix fixed and give control to
// the teacher at either of two points, without revealing future draws.
function diagnose(seed,state,base){
  if(!state.cells) return {at248:0,at249:0};
  const at248=teach(state,null,50000);
  const three=play(seed,'danger',base,state,249);
  let at249=0;
  if(three.cells){
    for(const food of empty(three.cells)){
      const value=teach({...three,food},null,50000);
      if(value===null){at249=null;break;}
      at249+=value;
    }
  }
  return {at248,at249};
}

function run({weights,train,dev,test}){
  const base=makePlayer(board,{neural:true,weights},true,true);
  const starts=openings(base,...train).map(r=>r.state);
  const {rows,roots,unknown}=examples(starts,base);
  const training={games:train[1],reached:roots/4,roots,unknown,pairs:rows.length};
  const validation=openings(base,...dev);
  const reference=validation.reduce((s,{seed,state})=>s+evaluate(seed,state,base).wins,0);
  const trials=[];
  let best=null;
  for(const depth of [3,5,7,9]){
    const model=tree(rows,depth,16);
    const policy=student(base,model);
    const games=validation.map(({seed,state})=>evaluate(seed,state,policy));
    const wins=games.reduce((s,r)=>s+r.wins,0);
    trials.push({depth,wins});
    if(!best || wins>best.wins) best={depth,wins,model};
  }
  // Freeze the best student before generating any test positions.
  const policy=student(base,best.model);
  const results=openings(base,...test).map(({seed,state},i)=>{
    const parent=evaluate(seed,state,base);
    const candidate=evaluate(seed,state,policy);
    // Verify both resumed trajectories against fresh games from reset.
    if(i<3 || (state.cells && i%40===0)){
      for(const [player,outcome] of [[base,parent],[policy,candidate]]){
        const game=play(seed,'danger',player);
        for(const key of ['score','steps','stop']) assert.equal(game[key],outcome[key]);
      }
    }
    return {seed,parent,candidate,oracle:diagnose(seed,state,base)};
  });
  return {training,reference,trials,best,results};
}

function explain({weights,model,seed}){
  const base=makePlayer(board,{neural:true,weights},true,true);
  const candidate=student(base,model);
  const [{state}]=openings(base,seed,1);
  let first=null;
  const result={};
  for(const [name,policy] of [['parent',base],['candidate',candidate]]){
    const trace=[];
    const observe=(cells,food,stall)=>{
      const action=policy(cells,food,stall);
      if(name==='parent' && !first){
        const other=candidate(cells,food,stall);
        if(other!==action)
          first={head:cells.at(-1),food,stall,parent:action,candidate:other};
      }
      return action;
    };
    if(state.cells){
      const three=play(seed,'danger',observe,state,249);
      endings(seed,policy,three,trace);
    }
    result[name]={trace,game:evaluate(seed,state,policy)};
  }
  return {first,...result};
}

module.exports={endings,run};
if(require.main===module){
  const config=JSON.parse(fs.readFileSync(0,'utf8'));
  console.log(JSON.stringify(config.model===undefined?run(config):explain(config)));
}
