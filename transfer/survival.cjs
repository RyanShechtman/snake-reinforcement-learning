'use strict';
const fs=require('node:fs');
const {board,play}=require('./benchmark.cjs');
const {adapter,SWITCH}=require('./adapter.cjs');
const {first,n,weights,until}=JSON.parse(fs.readFileSync(0,'utf8'));

function measure(seed,policy){
  const milestones={};
  let choices=0;
  const result=play(seed,'danger',(cells,food,stall,last)=>{
    const score=cells.length-3;
    if(!stall && [100,150,200,241,248].includes(score)) milestones[score]=choices;
    choices++;
    return policy(cells,food,stall,last);
  });
  const {score,steps,stop}=result;
  if(steps!==choices) throw Error('Unexpected action count');
  return {score,steps,stop,milestones};
}

const players=until.map(cut=>adapter(board,weights,cut));
for(let seed=first;seed<first+n;seed++){
  const scores=players.map(p=>measure(seed,p));
  console.log(JSON.stringify({seed,scores,switchAt:SWITCH}));
}
