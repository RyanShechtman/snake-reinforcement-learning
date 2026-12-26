'use strict';

// Keep the real tail occupied for one extra tick in the network's release
// schedule. The training rules make the oldest entry traversable immediately.
// No change to the real body, food distribution, scores or available logits.
const SWITCH=241;
function adapter(board,weights,until=SWITCH){
  // The in-tab runner and offline replay already bundle the evaluator.
  const create=typeof makePlayer==='function'?makePlayer:require('../portable_game.js').makePlayer;
  const model={neural:true,weights};
  const strict=create(board,model,true,true);
  const trained=create(board,model,true,false);
  return (cells,food,stall,previous=-1)=>{
    if(cells.length-3<until && previous>=0 && previous!==food){
      return trained([previous,...cells],food,stall);
    }
    return strict(cells,food,stall);
  };
}

// Every game supplies a tail-first observation and consumes a compass direction.
// Only the Google experiment uses the calibrated release schedule.
function controller(board,weights,releaseUntil=null){
  const create=typeof makePlayer==='function'?makePlayer:require('../portable_game.js').makePlayer;
  const model={neural:true,weights};
  const scheduled=releaseUntil===null?null:adapter(board,weights,releaseUntil);
  const regular=scheduled?null:create(board,model,true,false);
  const blocked=scheduled?null:create(board,model,true,true);
  return ({cells,food,stall,heading,previous,tailBlocked=false,unseenFood=false})=>{
    const action=scheduled ? scheduled(cells,food,stall,previous) :
      (tailBlocked?blocked:regular)(cells,food,stall,{heading,unseenFood});
    return {action,direction:(heading+[0,3,1][action])%4};
  };
}
if(typeof module!=='undefined') module.exports={adapter,SWITCH,controller};
