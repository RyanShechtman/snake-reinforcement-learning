'use strict';
const {createHash}=require('node:crypto');
const fs=require('node:fs');
const {geometry}=require('../portable_game.js');
const {controller}=require('./adapter.cjs');
const engines=require('./engines.cjs');

function play({engine,width,height,seed,target},weights,draw){
  const wrap=engine==='functional';
  if(!wrap && engine!=='delayed') throw Error('Unknown engine');
  const board=geometry(width,height,wrap);
  if(!Number.isInteger(target)||target<1||target>board.size-1)
    throw Error('Unsupported apple target');
  const decide=controller(board,weights);
  const game=engines[engine](width,height,seed);
  const hash=createHash('sha256');
  let frame=game.observe(),heading=1,stall=0,steps=0,crossings=0,at100=null;
  function finish(stop){
    return {engine,width,height,seed,target,stop,score:frame.score,steps,at100,crossings,
            digest:hash.digest('hex')};
  }
  if(frame.invalid) return finish('invalid_reset');
  for(;;){
    const {cells,food,tailBlocked,score}=frame;
    const {direction}=decide({cells,food,stall,heading,tailBlocked});
    const from=cells.at(-1);
    hash.update(JSON.stringify([cells,food,score,direction]));
    if(draw) draw(frame,direction,steps);
    game.step(direction);
    steps++;
    frame=game.observe();
    if(frame.crashed) return finish('collision');
    const to=frame.cells.at(-1);
    if(to!==board.nb[from*8+2*direction]||frame.score!==score+Number(to===food))
      throw Error('Engine movement or score disagrees with the observation');
    if(Math.abs(board.row[from]-board.row[to])+Math.abs(board.col[from]-board.col[to])>1)
      crossings++;
    heading=direction;
    stall=frame.score===score?stall+1:0;
    if(frame.score===100 && at100===null) at100=steps;
    if(frame.score===target || stall>=board.size){
      if(draw) draw(frame,null,steps);
      return finish(frame.score===target ? (frame.cells.length===board.size?'filled':'target') : 'stall_limit');
    }
  }
}

function terminal({width,height,engine,seed,fps}){
  const timer=new Int32Array(new SharedArrayBuffer(4));
  return ({cells,food,score},direction,step)=>{
    const grid=Array(width*height).fill('  ');
    grid[food]='\x1b[91m* \x1b[0m';
    for(const p of cells) grid[p]='\x1b[36m[]\x1b[0m';
    grid[cells.at(-1)]='\x1b[92m@@\x1b[0m';
    const border='+'+'--'.repeat(width)+'+';
    const rows=Array.from({length:height},(_,y)=>'|'+grid.slice(y*width,(y+1)*width).join('')+'|');
    process.stderr.write(['\x1b[HNeural Snake  /  '+engine+'  /  seed '+seed,border,...rows,border,
      'Apples '+score+'    Moves '+step+'\x1b[K',''].join('\n'));
    if(direction!==null) Atomics.wait(timer,0,0,1000/fps);
  };
}

module.exports={play};
if(require.main===module){
  const {weights,jobs,fps,record}=JSON.parse(fs.readFileSync(0,'utf8'));
  if(fps) process.stderr.write('\x1b[2J');
  for(const job of jobs){
    const frames=[];
    const capture=({cells,food,score},direction)=>
      frames.push([cells.at(-1),food,cells.length,score,direction]);
    const result=play(job,weights,record?capture:fps?terminal({...job,fps}):null);
    if(record) result.frames=frames;
    console.log(JSON.stringify(result));
  }
}
