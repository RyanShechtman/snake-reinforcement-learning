'use strict';
// A local stress test of the observation adapter. There is no animation,
// browser, visual noise, or claim to reproduce an external game's RNG.
const fs=require('node:fs');
const {geometry,makePlayer}=require('../portable_game.js');
const draws=require('../portable_rng.js');
const board=geometry(17,15);

function play(seed,encoding,decide,start=null,pauseAt=Infinity){
  const ranks=draws(seed,board.size);
  const cells=start ? start.cells.slice() : [120,121,122];
  let {dir=1,food=131,stall=0,previous=-1,steps=0}=start || {};
  let lastCell;
  const row=(steps,stop)=>({seed,encoding,score:cells.length-3,steps,stop,lastCell});
  for(let step=steps+1;step<=252*255;step++){
    if(food===-1){
      const occupied=new Set(cells);
      let index=ranks[cells.length-3];
      for(let p=0;p<board.size;p++){
        if(!occupied.has(p) && index--===0){ food=p; break; }
      }
    }
    if(cells.length-3===pauseAt)
      return {cells,dir,food,stall,previous,steps:step-1};
    const context=encoding==='history' && previous>=0 && previous!==food ?
      [previous,...cells] : cells;
    const a=decide(context,food,stall,previous);
    dir=(dir+[0,3,1][a])%4;
    const to=board.nb[cells.at(-1)*8+dir*2];
    // With a blocked tail, only the apple can be entered on this move.
    // Record the geometry after the decision, without feeding it to the policy.
    if(cells.length===board.size-1) lastCell={seed,encoding,head:cells.at(-1),food,to};
    if(to===board.size || cells.includes(to)) return row(step,to===cells[0]?'tail':'collision');
    if(to===food){
      if(previous===to) previous=-1;
      food=-1;
      stall=0;
    }else{
      previous=cells.shift();
      stall++;
    }
    cells.push(to);
    if(stall===255) return row(step,'timeout');
    if(cells.length===board.size) return row(step,'filled');
  }
  throw Error('Exceeded episode length');
}

module.exports={play,board};
if(require.main===module){
  const {weights,first,games}=JSON.parse(fs.readFileSync(0,'utf8'));
  const model={neural:true,weights};
  for(let seed=first;seed<first+games;seed++)
    for(const method of ['simulator','danger','history'])
      console.log(JSON.stringify(play(seed,method,makePlayer(board,model,true,method!=='simulator'))));
}
