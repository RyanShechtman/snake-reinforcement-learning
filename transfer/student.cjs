'use strict';
// Inference is a single comparison of each candidate against the neural
// favorite. All three actions receive finite scores, including collisions.
const {geometry}=require('../portable_game.js');
const board=geometry(17,15);
const {row,col,nb}=board;
const distance=(a,b)=>Math.abs(row[a]-row[b])+Math.abs(col[a]-col[b]);
const adjacent=(a,b)=>distance(a,b)===1;

function features(cells,food,stall){
  const head=cells.at(-1), tail=cells[0];
  const dir=[-17,1,17,-1].indexOf(head-cells.at(-2));
  const open=new Uint8Array(256);
  open.fill(1,0,255);
  for(const p of cells) open[p]=0;
  const gaps=[];
  for(let p=0;p<255;p++) if(open[p]) gaps.push(p);
  return [0,3,1].map((rotation,a)=>{
    const p=nb[head*8+2*((dir+rotation)%4)];
    const eat=+(p===food);
    const rest=gaps.filter(q=>q!==p);
    if(!eat) rest.push(tail);
    // Static vacancy geometry, in the same frame as the base features.
    const nextTail=cells[1-eat];
    let links=0,isolated=0,exits=0,dead=0,chain=0,foodDegree=0,near=0;
    for(const q of rest){
      const degree=rest.reduce((n,r)=>n+adjacent(q,r),0);
      links+=degree;
      isolated+=degree===0;
      if(adjacent(q,p)){
        exits++;
        chain+=degree;
        if(!degree && (q===food || !adjacent(q,nextTail))) dead++;
      }
      if(q===food) foodDegree=degree;
      near+=adjacent(q,nextTail);
    }
    return [1-open[p],eat,exits,dead,chain,links/2,isolated,near,
            +adjacent(p,tail),+adjacent(p,cells[1]),+adjacent(p,food),
            foodDegree,+(a===0),+(food%2===0),+(head%2===0),
            p===255?0:distance(head,food)-distance(p,food),
            +adjacent(tail,food),Math.floor(stall/32)];
  });
}

function student(base,tree){
  return function decide(cells,food,stall){
    const favorite=base(cells,food,stall);
    if(cells.length!==251) return favorite;
    const x=features(cells,food,stall);
    let best=0,choice=favorite;
    for(let a=0;a<3;a++){
      if(a===favorite) continue;
      const pair=x[a].concat(x[favorite]);
      let node=tree;
      while(typeof node!=='number')
        node=pair[node.j]<=node.t?node.left:node.right;
      if(node>best){choice=a;best=node;}
    }
    return choice;
  };
}

module.exports={features,student};
