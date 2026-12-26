'use strict';
// Offline only. Values count how many of six equiprobable future food
// sequences allow a win under optimal continuation. See ENDGAME.md.
const {board}=require('./benchmark.cjs');
const {features}=require('./student.cjs');

function teach(start,collect,cap=10000){
  if(![251,252].includes(start.cells.length)) throw Error('Expected three or four vacancies');
  const {nb,row,col}=board;
  const close=(p,q)=>Math.abs(row[p]-row[q])+Math.abs(col[p]-col[q])===1;
  const cells=start.cells.slice(), empty=[];
  for(let p=0;p<255;p++) if(!cells.includes(p)) empty.push(p);
  let visits=0;
  function value(first,dir,food,stall,free){
    // With three free cells, white food precludes a filled board.
    if(free.length===3 && food%2) return 0;
    if(++visits>cap) return null;
    const head=cells.at(-1), tail=cells[first];
    const options=[];
    for(const [a,r] of [0,3,1].entries()){
      const d=(dir+r)%4,to=nb[head*8+2*d];
      if(!free.includes(to))continue;
      const rest=free.filter(p=>p!==to);
      let v=0;
      if(to===food && free.length===3){
        // One of two draws can win iff the remaining white cell
        // touches both the head and the last black cell.
        v=Number(close(rest[0],rest[1]) && rest.some(q=>close(q,to)));
      } else if(to===food || stall<254){
        cells.push(to);
        if(to===food){
          for(const q of rest){
            if(q%2)continue;
            const win=value(first,d,q,0,rest);
            if(win===null){v=null;break;}
            v+=win;
          }
        }else{
          rest.push(tail);
          v=value(first+1,d,food,stall+1,rest);
        }
        cells.pop();
      }
      options.push({a,to,value:v});
    }
    if(options.some(x=>x.value===null)) return null;
    const best=Math.max(0,...options.map(x=>x.value));
    // Never label a budget cutoff as a loss. Fully resolved subtrees
    // still supply training examples even when their root is unknown.
    if(collect && free.length===4 && options.some(x=>x.value<best))
      collect(cells.slice(first),food,stall,options);
    return best;
  }
  return value(0,start.dir,start.food,start.stall,empty);
}

// Greedy least-squares splits on pairwise advantage labels.
function tree(rows,depth,min){
  const sum=rows.reduce((s,r)=>s+r.y,0);
  const n=rows.length;
  const avg=sum/n;
  if(!depth||n<min*2||Math.abs(sum)===n)return avg;
  let best=null,gain=0;
  for(let j=0;j<rows[0].x.length;j++){
    const bins=new Map();
    for(const {x,y} of rows){
      const b=bins.get(x[j])||[0,0];b[0]++;b[1]+=y;bins.set(x[j],b);
    }
    let k=0,s=0;
    for(const t of [...bins.keys()].sort((a,b)=>a-b)){
      const [c,v]=bins.get(t);
      k+=c;s+=v;
      if(k<min||n-k<min)continue;
      const g=s*s/k+(sum-s)**2/(n-k)-sum*avg;
      if(g>gain){gain=g;best={j,t};}
    }
  }
  if(!best)return avg;
  const {j,t}=best;
  return {...best,left:tree(rows.filter(r=>r.x[j]<=t),depth-1,min),
                  right:tree(rows.filter(r=>r.x[j]>t),depth-1,min)};
}

function examples(starts,net){
  const rows=[];
  let unknown=0,roots=0;
  for(const state of starts){
    if(!state.cells) continue;
    // At this score food is newly drawn. Cover each possible placement
    // for training and deduplicate identical states within a root.
    const occupied=new Set(state.cells);
    for(let p=0;p<255;p++){
      if(occupied.has(p))continue;
      const seen=new Set();
      const value=teach({...state,food:p},(body,food,stall,options)=>{
        if(seen.size>=80) return;
        const id=body.join(',');
        if(seen.has(id)) return;
        seen.add(id);
        const favorite=net(body,food,stall);
        const x=features(body,food,stall);
        const values=[0,1,2].map(a=>options.find(o=>o.a===a)?.value??-1);
        for(let a=0;a<3;a++){
          if(values[a]===values[favorite])continue;
          rows.push({x:x[a].concat(x[favorite]),y:Math.sign(values[a]-values[favorite])});
        }
      });
      roots++;
      if(value===null) unknown++;
    }
  }
  if(!rows.length) throw Error('No training pairs');
  return {rows,roots,unknown};
}

module.exports={teach,examples,tree};
