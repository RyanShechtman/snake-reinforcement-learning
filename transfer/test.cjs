'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {geometry,makePlayer}=require('../portable_game.js');
const draws=require('../portable_rng.js');
const {readPixels,matched,observe,nextTick}=require('./vision.cjs');
const {adapter,SWITCH}=require('./adapter.cjs');
const {verify}=require('./verify.cjs');
const {play}=require('./benchmark.cjs');
const {teach}=require('./teacher.cjs');
const {student}=require('./student.cjs');
const {endings}=require('./experiment.cjs');

const config=JSON.parse(fs.readFileSync(0,'utf8'));
const model={neural:true,weights:config.weights};

// Compare the public single-step interface with the original simulator on
// every decision. Only the test harness has access to simulator observations.
let decisions=0;
for(const n of [10,15,16]){
  const board=geometry(n), game=makePlayer(board,model);
  const decide=makePlayer(board,model,true);
  for(const seed of [1650387,1650086]){
    const start=Math.floor(n/2)*(n+1)-2;
    const cells=[start-2,start-1];
    let lastLength=3, stall=0;
    game(seed,draws(seed,board.size),(head,length,food,action)=>{
      if(action===null) return;
      cells.push(head);
      if(cells.length>length) cells.shift();
      if(length!==lastLength) stall=0;
      assert.equal(decide(cells,food,stall),action,'Move mismatch at '+decisions);
      decisions++;
      lastLength=length;
      stall++;
    });
  }
}
const rect=geometry(17,15);
assert.equal(rect.size,255);
for(let i=0;i<rect.size;i++){
  const r=Math.floor(i/17), c=i%17;
  assert.deepEqual([0,2,4,6].map(d=>rect.nb[i*8+d]),
    [r?i-17:255,c<16?i+1:255,r<14?i+17:255,c?i-1:255]);
}
const decide=makePlayer(rect,model,true);
const strict=makePlayer(rect,model,true,true);
const adjusted=adapter(rect,config.weights);
assert.equal(SWITCH,241);
// Previous is adjacent to the tail. If food appears there, the real
// observation must be used instead of adding a cell over the apple.
const corner=[0,1,18,19,36];
for(const food of [17,21,39,90]){
  const expected=food===17?strict(corner,food,0):decide([17,...corner],food,0);
  assert.equal(adjusted(corner,food,0,17),expected);
  assert.equal(adjusted(corner,food,0,-1),strict(corner,food,0));
}
assert.throws(()=>decide([15,16,17],22,0),/Disconnected/);
assert.throws(()=>decide([120,121,122],121,0),/occupied/);
assert.equal(decide([120,121,122],131,0),0);

// Reaching the stall limit on a non-eating move must preserve body length.
const almost={cells:[120,121,122,123],food:131,dir:1,stall:254,steps:300};
const expired=play(1,'danger',()=>0,almost);
assert.equal(expired.stop,'timeout');
assert.equal(expired.score,1);
assert.equal(expired.steps,301);
assert.equal(play(1,'danger',()=>0,{...almost,food:124},2).stall,0);

// This winding path leaves four consecutive vacancies along the last row.
// With food directly ahead, the strict-tail teacher finds one winning draw.
const cells=Array.from({length:251},(_,i)=>Math.floor(i/17)%2?i+16-2*(i%17):i);
assert.equal(adjusted(cells,251,0,17),strict(cells,251,0));
const four={cells,food:251,dir:1,stall:0};
assert.equal(teach(four,null,0),null);
assert.equal(teach(four),1);
assert.equal(teach({...four,food:252}),0);
const three=play(5,'danger',()=>0,four,249);
assert.equal(endings(5,()=>0,three),1);
assert.equal(cells.length,251);
// Scores are learned. A deliberately bad tree can pick an occupied cell.
const bad=student(()=>0,{j:0,t:0,left:-1,right:1});
assert.equal(bad(cells,251,0),1);
assert.equal(bad(three.cells,three.food,0),0);

// Synthetic color patches. No screenshots or game assets required.
const width=360,height=320;
const pixels=new Uint8ClampedArray(width*height*4);
function patch(x,y,w,h,rgb){
  for(let i=y;i<y+h;i++) for(let j=x;j<x+w;j++) pixels.set(rgb,(i*width+j)*4);
}
const canvas={width,height,getContext:()=>({getImageData:()=>({data:pixels})})};
assert.throws(()=>readPixels(canvas,null),/default/);
patch(10,10,340,300,[165,213,73]);
const empty=readPixels(canvas,null);
assert.equal(empty.eyes,0);
assert.equal(empty.apple,-1);
patch(76,150,8,20,[255,255,255]);
patch(335,295,10,10,[230,65,30]);
const frame=readPixels(canvas,{grid:empty.grid});
assert.equal(frame.apple,254);
assert(Math.abs(frame.x-3)<.1 && Math.abs(frame.y-7)<.1);
assert.throws(()=>readPixels({...canvas,width:355},{grid:frame.grid}),/resized/);
patch(76,150,8,20,[165,213,73]);
patch(93,153,14,14,[65,121,239]);
const blink=readPixels(canvas,{grid:frame.grid,to:123});
assert.equal(matched(blink,122,1,false),null);
assert.equal(matched(blink,122,1,true),'silhouette');
assert.equal(matched({...blink,blue:17},122,1,true),null);
assert.equal(matched({...blink,eyes:45,x:5,y:7},122,1,true),null);
assert.equal(observe(blink,122,1,14,false),'silhouette');
assert.equal(observe(blink,122,1,14,true),null);
assert.equal(observe(blink,122,1,90,false),null);
const late={...blink,eyes:44,x:3.75,y:7};
assert.equal(observe(late,122,1,700,false),'eyes');
assert.equal(observe({...late,eyes:3},122,1,700,false),null);
assert.equal(nextTick(late,122,1,100,800),908);

for(const path of config.logs){
  const log=JSON.parse(fs.readFileSync(path,'utf8'));
  if(path.endsWith('live05.json')){
    // A dropped frame left the live score one ahead of the tracker.
    assert.throws(()=>verify(log,config),/Scoreboard mismatch/);
    continue;
  }
  console.log(path,verify(log,config));
  log.moves[0].action=(log.moves[0].action+1)%3;
  assert.throws(()=>verify(log,config),/Decision 1/);
}
console.log('Matched decisions',decisions);
