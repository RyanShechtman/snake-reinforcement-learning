'use strict';

// Each adapter exposes only the current frame and advances its upstream engine
// exactly once per action. Coordinates use x right, y down, and 0 = north.
const keys=['UP','RIGHT','DOWN','LEFT'];
const vectors=[{x:0,y:-1},{x:1,y:0},{x:0,y:1},{x:-1,y:0}];
const cell=(point,width)=>point.y*width+point.x;

function functional(width,height,seed){
  const {getInitialState}=require('@pedro-l9/functional-snake/dist/utils');
  const {nextMoves,nextState}=require('@pedro-l9/functional-snake/dist/core');
  let state=getInitialState({cols:width,rows:height},seed);
  return {
    observe(){
      const {snake,apple,score,hasSnakeCrashed}=state.frame;
      return {cells:snake.map(p=>cell(p,width)).reverse(),food:cell(apple,width),
              score,crashed:hasSnakeCrashed};
    },
    step(direction){
      // startGame queues input one tick ahead. Use the engine's queue and
      // transition separately so the agent sees the frame it is acting on.
      const moves=nextMoves([keys[direction]])(state);
      state=nextState({...state,moves},[]);
    }
  };
}

// Snake Game Engine uses Math.random, with no seed parameter. Scope a
// reproducible Mulberry32 stream to its synchronous constructor and ticks.
function seeded(seed){
  return ()=>{
    seed=(seed+0x6d2b79f5)|0;
    let z=Math.imul(seed^(seed>>>15),1|seed);
    z^=z+Math.imul(z^(z>>>7),61|z);
    return ((z^(z>>>14))>>>0)/4294967296;
  };
}

function delayed(width,height,seed){
  const {Snake}=require('snake-game-engine');
  const random=seeded(seed);
  function tick(fn){
    const original=Math.random;
    try{ Math.random=random; return fn(); }
    finally{ Math.random=original; }
  }
  let score=0,food,crashed=false,tailBlocked=false,invalid=false;
  const cells=[];
  const render={
    snakeRenderer(point){
      // The package samples inclusive upper bounds on reset. Don't silently
      // wrap, repair, or replace an out-of-bounds starting position.
      if(point.x>=width||point.y>=height) invalid=true;
      cells.push(cell(point,width));
      return {kind:'body'};
    },
    foodRenderer(point){ food=cell(point,width); return {kind:'food'}; },
    clearRenderer(sprite){ if(sprite.kind==='body') cells.shift(); }
  };
  const config={width,height,tickRate:10,continuousSpace:false,
    scoreConfig:{foodMultiplier:1,movementMultiplier:0,useSnakeLength:false,
      onScoreUpdate(value){ tailBlocked=value>score; score=value; }}};
  // Supply a manual clock through the engine's protected update hook.
  class ManualClock extends Snake { advance(){ this.update(); } }
  const game=tick(()=>new ManualClock(config,render,()=>{crashed=true;}));
  return {
    observe(){ return {cells:cells.slice(),food,score,tailBlocked,crashed,invalid}; },
    step(direction){
      game.setDirection(vectors[direction]);
      tick(()=>game.advance());
    }
  };
}

module.exports={functional,delayed,keys};
