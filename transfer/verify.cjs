'use strict';
// Offline consistency check, independent of Playwright and network access.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {geometry,makePlayer} = require('../portable_game.js');
const {adapter,SWITCH,controller}=require('./adapter.cjs');

function verify(log,config){
  assert.equal(log.sha256,config.sha256,'Different checkpoint');
  assert.equal(log.url,'https://www.google.com/fbx?fbx=snake_arcade');
  const board=geometry(17,15);
  if(log.clockVersion!==undefined || log.releaseUntil!==undefined){
    assert([2,3].includes(log.clockVersion));
    assert([0,SWITCH].includes(log.releaseUntil) && log.strictTail);
  }
  const decide=controller(board,config.weights,log.releaseUntil ?? null);
  const baseline=adapter(board,config.weights,0);
  const alternate=makePlayer(board,{neural:true,weights:config.weights},true,!log.strictTail);
  const cells=[120,121,122];
  let dir=1, food=log.moves[0].food, ms=-1, stall=0, turns=0, count=0, previous=-1;
  let changes=0,relocks=0;
  const milestones={};
  let differences=0,permissiveTail=0,strictTail=0,firstDifference=null,silhouettes=0;
  for(const m of log.moves){
    const label='Decision '+(count+1);
    assert(m.ms>ms,label);
    ms=m.ms;
    assert.equal(m.from,cells.at(-1),label);
    assert.equal(m.food,food,label);
    const {action,direction}=decide({cells,food,stall,heading:dir,previous,tailBlocked:!!log.strictTail});
    if(log.releaseUntil && baseline(cells,food,stall)!==action) changes++;
    assert.equal(action,m.action,label);
    // Compare the two danger encodings at the same recorded states. Never
    // feed the alternate action back to the game or to the next observation.
    const other=alternate(cells,food,stall);
    if(action!==other){
      differences++;
      if(firstDifference===null) firstDifference=count+1;
    }
    const hitsTail=a=>board.nb[m.from*8+2*((dir+[0,3,1][a])%4)]===cells[0];
    permissiveTail+=Number(hitsTail(log.strictTail?other:action));
    strictTail+=Number(hitsTail(log.strictTail?action:other));
    if(action) turns++;
    dir=direction;
    assert.equal(m.dir,dir,label);
    if(!m.seen && m.blue===undefined){
      assert.equal(count+1,log.moves.length,'Missing observation before final move');
      assert(['tracking_lost','policy_collision','tail_contact'].includes(log.stop));
      break;
    }
    const dest=board.nb[m.from*8+2*dir];
    assert(dest<board.size,label);
    if(log.clockVersion>=2){
      assert(Number.isInteger(m.lag)&&Number.isInteger(m.samples)&&m.samples>0,label);
      if(m.lag>80) relocks++;
      if(m.blue!==undefined) assert(m.lag>=12 && m.lag<=55 && !m.seen,label);
      assert(!cells.includes(dest),label);
    }
    // Camera observations are recorded in hundredths of a cell.
    if(m.seen){
      const dx=m.seen[0]/100-board.col[m.from],dy=m.seen[1]/100-board.row[m.from];
      const progress=[-dy,dx,dy,-dx][dir];
      assert(progress>=.44 && progress<=1.36 && Math.abs(dir%2?dy:dx)<=.46,label);
    }else{
      assert(Number.isInteger(m.blue) && m.blue>=18 && m.blue<=25 && dest!==cells[0],label);
      silhouettes++;
    }
    if(dest===food){
      const score=cells.length-2;
      if(score%50===0) milestones[score]=count+1;
      if(previous===dest) previous=-1;
      assert.notEqual(m.apple,food,label);
      assert((m.apple>=0 && m.apple<board.size && !cells.includes(m.apple)) ||
             (m.apple===-1 && cells.length+1===board.size),label);
      food=m.apple;
      stall=0;
    }else{
      assert.equal(m.apple,food,label);
      previous=cells.shift();
      stall++;
    }
    assert(!cells.includes(dest),label);
    cells.push(dest);
    count++;
  }
  const score=cells.length-3;
  assert.equal(log.score,score);
  assert.equal(log.displayed,String(score),'Scoreboard mismatch');
  if(log.stop==='target') assert.equal(score,log.target);
  else if(log.stop==='filled') assert.equal(score,252);
  else if(log.stop==='stall_limit') assert.equal(stall,board.size);
  else assert(['tracking_lost','policy_collision','tail_contact'].includes(log.stop) && count+1===log.moves.length);
  return {score,decisions:log.moves.length,observedMoves:count,turns,silhouettes,stop:log.stop,
          milestones,
          ...(log.clockVersion>=2?{relocks,changesFromLegacy:changes}:{}),
          ruleCheck:{differences,permissiveTail,strictTail,firstDifference}};
}

module.exports={verify};
if(require.main===module){
  const config=JSON.parse(fs.readFileSync(0,'utf8'));
  for(const path of config.logs){
    const result=verify(JSON.parse(fs.readFileSync(path,'utf8')),config);
    console.log(path,JSON.stringify(result));
  }
}
