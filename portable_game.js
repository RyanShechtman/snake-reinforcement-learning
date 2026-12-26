// Independent headless implementation. Validated against the Python logs by
// portable_benchmark.py. Takes a JSON experiment description on stdin.
'use strict';

function geometry(n,height=n,wrap=false) {
  const size=n*height, period=size-size%2;
  const row=new Int32Array(size), col=new Int32Array(size);
  const nb=new Int32Array(size*8);
  const dr=[-1,-1,0,1,1,1,0,-1], dc=[0,1,1,1,0,-1,-1,-1];
  for(let p=0;p<size;p++){
    row[p]=Math.floor(p/n); col[p]=p%n;
    for(let j=0;j<8;j++){
      const r=row[p]+dr[j], c=col[p]+dc[j];
      nb[8*p+j]=wrap ? ((r+height)%height)*n+(c+n)%n :
        (r<0||r>=height||c<0||c>=n)?size:r*n+c;
    }
  }
  return {n,height,size,period,nb,row,col,wrap};
}

function orderFor(n) {
  const ranks=new Int32Array(n*n), odd=n%2, mid=Math.floor(n/2);
  const path=[];
  for(let r=odd;r<n;r++) path.push(r*n);
  for(let r=n-1;r>=2*odd;r--) for(let c=1;c<n;c++)
    path.push(r*n+(r%2===odd?n-c:c));
  if(odd){
    for(let c=n-1;c>1;c--) path.push((1-c%2)*n+c,(c%2)*n+c);
    path.push(1); path.reverse(); path.push(0);
  }
  path.forEach((p,i)=>{ranks[p]=i;});
  if(odd) ranks[n+1]=ranks[0];
  const h=mid*(n+1)-2;
  if(mid<5||ranks[h]<ranks[h-1]){
    for(let r=0;r<n;r++) ranks.subarray(r*n,r*n+n).reverse();
  }
  if(ranks[h]<ranks[h-1]) for(let p=0;p<n*n;p++) ranks[p]=path.length-1-ranks[p];
  if(ranks[h]-ranks[h-2]!==2) throw Error('Bad reset alignment');
  return ranks;
}

const turn=[0,6,2];
function makePlayer(board,model,observationsOnly=false,strictTail=false) {
  const {n,height,size,period,nb,row,col,wrap}=board, w=model.weights;
  if((n!==height||wrap) && !(model.neural && observationsOnly))
    throw Error('Rectangles and wrapping require an external neural observation');
  const scale=Math.sqrt(size);
  const body=new Int32Array(size+1), ring=new Int32Array(size);
  const seen=new Int32Array(size), stack=new Int32Array(size);
  const x=new Float64Array(33);
  const rank=model.neural ? null : (model.order||orderFor(n));
  const delta=(gap,span)=>wrap && Math.abs(gap)*2>span ? gap-Math.sign(gap)*span : gap;
  const dist=(a,b)=>Math.abs(delta(row[a]-row[b],height))+Math.abs(delta(col[a]-col[b],n));
  let found=0;
  function forage(head,tail,first,len,food,dir) {
    const t=(len-3)/(size-4), gap=(rank[tail]-rank[head]+period)%period;
    const target=((rank[food]-rank[head]+period)%period)||period;
    const d0=dist(head,food);
    for(let j=0;j<12;j++) x[j]=w.length===12?w[j]:(1-t)*w[j]+t*w[j+12];
    let best=-Infinity, choice=0;
    for(let a=0;a<3;a++){
      const p=nb[head*8+((dir+turn[a])%8)], pos=p===size?head:p;
      const d=(rank[pos]-rank[head]+period)%period, margin=gap-d, jump=+(d>1);
      let z=12*x[0]*(p===size||body[p]>first)+8*x[1]*(d>gap)+8*x[2]*(d>target)
          +4*x[3]*(p===food)+x[4]*(d0-dist(pos,food))+x[5]*Math.min(d,80)/20
          +x[6]*(a!==0)+x[7]*jump+x[8]*jump*len/(period/2)
          +x[9]*jump*Math.min(1,Math.max(0,margin/40))+x[10]*jump*(target<gap)
          +x[11]*jump/Math.max(1,d0);
      if(w.length>=26) z+=w[25]*jump*(margin<w[24]);
      if(w.length===32) z+=jump*(w[26]*d/Math.max(1,Math.min(gap,target))+w[27]*(d<n)
        +w[28]*(target-gap)/period+w[29]*gap/(size-len)+w[30]*(target-d<n)+w[31]*(margin<n));
      if(z>best){best=z;choice=a;}
    }
    return choice;
  }

  function components(head,first,food,dir) {
    // Stamp visited cells to share the same free region across non-eating actions.
    const base=found;
    for(let a=0;a<3;a++){
      const p=nb[head*8+((dir+turn[a])%8)];
      x[24+a]=x[27+a]=x[30+a]=0;
      if(p===size||body[p]>first||(strictTail&&body[p]===first)) continue;
      if(p!==food && seen[p]>base) {
        const other=seen[p]-base-1;
        if(other<3){
          x[24+a]=x[24+other]; x[27+a]=x[27+other]; x[30+a]=x[30+other];
          continue;
        }
      }
      const cutoff=first+(p!==food), stamp=base+(p===food?4:a+1);
      stack[0]=p; seen[p]=stamp;
      let top=1, count=1;
      while(top>0){
        const here=stack[--top]*8;
        for(let j=0;j<8;j+=2) {
          const q=nb[here+j];
          if(q===size) continue;
          if(body[q]===cutoff) x[27+a]=1;
          if(body[q]<cutoff && seen[q]!==stamp) {
            seen[q]=stamp; stack[top++]=q; count++;
          }
        }
      }
      x[24+a]=count;
      x[30+a]=+(seen[food]===stamp);
    }
    found+=4;
  }

  function add(z,start,features) {
    for(let i=0;i<features.length;i++) z+=w[start+i]*features[i];
    return z;
  }

  function projection(from,to,d){
    const gap=d%4===0?delta(row[to]-row[from],height):delta(col[to]-col[from],n);
    return gap*(d===2||d===4?1:-1);
  }

  function separation(cell,cutoff){
    let gap=size;
    for(let j=0;j<6;j+=2){
      const b=body[nb[cell*8+j]];
      if(b<cutoff) continue;
      for(let k=j+2;k<8;k+=2){
        const c=body[nb[cell*8+k]];
        if(c>=cutoff) gap=Math.min(gap,Math.abs(b-c));
      }
    }
    return gap;
  }

  function pockets(p,tail,food,first,len,space,access,visible,soon){
    const eat=+(p===food), cut=first+1-eat, slide=x[22], pressure=x[17];
    let dead=0,choke=0,touch=0,release=0,degree=0,links=0,foodCut=0,tailDegree=0;
    for(let j=0;j<8;j+=2){
      const t=nb[tail*8+j];
      if(t!==size&&t!==p&&body[t]<first) tailDegree++;
      const q=nb[p*8+j];
      if(q===size||body[q]>=cut) continue;
      degree++;
      let count=0, lag=size;
      for(let k=0;k<8;k+=2){
        const r=nb[q*8+k];
        if(r===p||r===size) continue;
        if(body[r]<cut) count++;
        else lag=Math.min(lag,body[r]-cut);
      }
      dead+=+(count===0&&lag>0); choke+=+(count===1);
      links+=+(lag===0); release+=+(lag===1);
      if(q===food){ touch=1; foodCut=+(count===0&&lag>0); }
    }
    return [soon===0,degree,x[9]+x[10],dead,links,choke,touch,touch*(degree===1),
      slide*(dist(tail,food)===1),foodCut,slide,space===1,space===2,access,
      access*eat,pressure*eat,slide*(len%2===0),degree*(len%2),pressure*slide,
      slide*visible,degree>=2,slide*tailDegree,release,(soon===0)*visible,visible,
      x[2],x[4],soon/4,x[5],space/(size-len+1),eat];
  }

  function vacancyStats(p,tail,food,first,len,space,access,visible){
    const cut=first+(p!==food), f=new Float64Array(14);
    for(let q=0;q<size;q++){
      if(q===p||body[q]>=cut) continue;
      const stamps=[];
      let edge=false,touch=false,near=false,links=0,gap=len;
      for(let j=0;j<8;j+=2){
        const r=nb[q*8+j];
        if(r===size){edge=true;continue;}
        const stamp=(r===p?first+len:body[r]);
        if(r===p) touch=true;
        if(stamp===cut) near=true;
        if(stamp<cut) links++;
        else {
          for(const other of stamps) gap=Math.min(gap,Math.abs(other-stamp));
          stamps.push(stamp);
        }
      }
      const alone=links===0, fragile=alone&&gap>2;
      const flags=[alone,fragile,links===1,gap===2,q===food&&fragile,q===food&&gap===2,
        alone&&!touch,fragile&&!touch,alone&&touch,edge&&alone,links>=2,q===tail&&alone,
        q===tail&&fragile,near&&fragile];
      for(let k=0;k<f.length;k++) f[k]+=flags[k];
    }
    return [...f,x[22],space,(len%2)*x[22],access,x[1]*access,x[17]*x[22],
      x[2],x[3],x[1],x[4],visible,x[22]*visible];
  }

  const pairs=[], prior=new Float64Array(3);
  function choiceFeatures(z,p,tail,food,first,len,stall,soon,access,visible,space){
    const cut=first+(p!==food), free=size-len;
    let gap=size,earliest=size,near=0,empty=0,late=0,edge=0;
    const ages=[];
    for(let j=0;j<8;j+=2){
      const q=nb[food*8+j];
      if(q===size) edge=1;
      else if(body[q]<first) empty++;
      else {
        const delay=body[q]-first;
        earliest=Math.min(earliest,delay);
        near+=+(delay<=free);
        late+=+(delay+stall>=size);
        for(const age of ages) gap=Math.min(gap,Math.abs(age-delay));
        ages.push(delay);
      }
    }
    let degree=0,lonely=0,close=0,links=0,tailSpace=0,seals=0;
    for(let j=0;j<8;j+=2){
      const t=nb[tail*8+j];
      tailSpace+=+(t!==size&&body[t]<first&&t!==p);
      const q=p===size?size:nb[p*8+j];
      if(q===size) continue;
      if(body[q]>=cut){close+=+(body[q]-cut<free);continue;}
      degree++;
      let neighbors=0;
      for(let k=0;k<8;k+=2){
        const r=nb[q*8+k];
        if(r===size||r===p) continue;
        neighbors+=+(body[r]<cut);
        links+=+(body[r]===cut);
      }
      lonely+=+(neighbors===0);
      seals+=+(q===food&&neighbors===0);
    }
    const distance=p===size?height-row[food]+col[food]:dist(p,food);
    return [...x.subarray(0,24),Math.max(-2,Math.min(2,z/10)),access,visible,
      space/(free+1),space/Math.max(1,x[24],x[25],x[26]),space===1,space===2,
      space<=4,1/free,len%2,soon===0,soon===1,soon===2,edge,gap===2,gap<=4,
      Math.min(gap,12)/12,earliest/size,earliest>free,empty/2,near/2,late/2,
      distance===1,distance<=2,degree/2,lonely,close/2,links,tailSpace/2,seals,
      x[22]*visible,x[1]*access,x[2]*visible,x[5]*x[4],
      Math.min(1,(size-stall)/Math.max(1,earliest)),Math.min(1,stall/50)];
  }

  function choiceScore(f){
    let delta=0;
    for(let i=392;i<2376;i+=62){
      let v=w[i+60];
      for(let k=0;k<60;k++) v+=f[k]*w[i+k];
      delta+=Math.max(0,v)*w[i+61];
    }
    return delta*w[2376];
  }

  function contrast(f,preferred){
    let value=0;
    for(let i=392;i<6248;i+=122){
      let v=w[i+120];
      for(let k=0;k<60;k++){
        v+=f[k]*w[i+k];
        v+=(f[k]-preferred[k])*w[i+60+k];
      }
      value+=Math.max(0,v)*w[i+121];
    }
    return value;
  }

  function vacancyFeatures(head,tail,food,first,len,p){
    const v=new Float64Array(36), free=size-len, cut=first+(p!==food);
    const color=q=>(Math.floor(q/n)+q%n)%2;
    for(let k=0;k<5;k++) v[k]=+(free===k+2);
    v[5]=color(head); v[6]=color(food); v[7]=color(p);
    for(let q=0;q<size;q++){
      if(q===p||body[q]>=cut) continue;
      const c=color(q), stamps=[];
      let edge=false,touch=false,exits=0,turns=0,earliest=size;
      for(let j=0;j<8;j+=2){
        const r=nb[q*8+j];
        if(r===size){edge=true;continue;}
        touch||=r===p;
        const stamp=r===p?first+len:body[r];
        if(stamp<cut){exits++;continue;}
        for(const other of stamps){
          if(Math.abs(stamp-other)===2){
            turns++;
            earliest=Math.min(earliest,Math.min(stamp,other)-cut);
          }
        }
        stamps.push(stamp);
      }
      const fragile=exits===0&&turns===0;
      const global=[turns>0,fragile,q===food&&fragile,q===food&&turns>1,
                    q===tail&&fragile,touch&&fragile,q===tail&&turns>0,dist(q,food)===2];
      const local=[turns>0,turns>1,exits===0,fragile,edge&&fragile,exits===1,touch,
                   earliest<=free,earliest<size&&earliest>size/2,touch&&exits>0];
      global.forEach((flag,k)=>v[8+k]+=flag);
      local.forEach((flag,k)=>v[16+2*k+c]+=flag);
    }
    return v;
  }

  function finalValue(f,preferred){
    let total=0;
    for(let i=6250;i<12458;i+=194){
      let v=w[i+192];
      for(let k=0;k<96;k++){
        v+=f[k]*w[i+k];
        v+=(f[k]-preferred[k])*w[i+96+k];
      }
      total+=Math.max(0,v)*w[i+193];
    }
    return total;
  }

  function residual(z,a,d,head,tail,food,first,len,access,frac){
    const p=nb[head*8+d], eat=+(p===food), space=x[24+a], visible=x[30+a];
    const fill=x[16], pressure=x[17], free=size-len;
    let soon=4;
    if(p!==size) for(let j=0;j<8;j+=2){
      const delay=body[nb[p*8+j]]-first-(1-eat);
      if(delay>=0) soon=Math.min(soon,delay);
    }
    z=add(z,178,[x[2]*(1-fill),x[2]*fill,x[3]*(1-fill),x[2]*pressure,
      x[4]*(1-fill),x[4]*fill,x[6]*(1-fill),x[22]*fill,frac,frac*fill,access,x[0],
      space===1&&access>0,eat*(1-access),eat*(1-access)*(space<=2),eat*x[7],
      eat&&free===1,space===2,x[13],x[9]+x[10],x[5]*fill,eat*fill,
      x[22]*pressure,visible,visible*fill,x[2]*visible,x[2]*(1-visible),
      soon===0,soon===1,soon===2]);
    if(w.length>=234&&fill<.8&&p!==size){
      const along=projection(head,food,d);
      let ray=0,sight=0,edges=0,side=0,narrow=0,openings=0;
      // A line of sight can loop back to its origin on a wrapping board.
      for(let q=p;q!==size&&q!==head&&body[q]<=first;q=nb[q*8+d]){
        ray++; if(q===food) sight=1;
      }
      for(let j=-2;j<=2;j+=2){
        const q=nb[p*8+(d+j+8)%8];
        if(q===size) edges++;
        else if(body[q]<=first){
          let degree=0;
          for(let k=0;k<8;k+=2){
            const r=nb[q*8+k];
            if(r!==p&&r!==size&&body[r]<=first) degree++;
          }
          narrow+=+(degree===0); openings+=+(degree===1);
        } else side+=j/2;
      }
      z+=Math.min(1,(.8-fill)*10)*add(0,208,[along/scale,along*visible/scale,x[3],x[2],
        x[2]*visible,x[4],x[10],x[9],x[13]+edges/2,x[5],x[14],ray/scale,sight,x[13],
        x[22],x[12],access,x[6],along===0,d%4===0,edges,frac,narrow,openings,side,x[21]]);
    }
    if(w.length>=279&&fill<.6&&p!==size){
      let span=0,toward=0,covered=0,sight=0,near=0,clear=0,age=0,blocked=0,straight=0;
      for(let j=0;j<8;j+=2){
        const along=projection(p,food,j);
        let q=nb[p*8+j], count=0;
        while(q!==size&&q!==p&&body[q]<=first){
          count++; sight+=+(q===food); q=nb[q*8+j];
        }
        span+=count;
        if(j===d) straight=count/scale;
        if(along>0){
          toward+=count; covered+=Math.min(count,along);
          near+=+(count>0); clear+=+(count>=along);
          if(count<along){ blocked+=1/(1+count); age+=(body[q]-first)/size; }
        }
      }
      z+=add(0,259,[span/scale,toward/scale,covered/scale,sight,near,clear,age,blocked,straight,
        x[2],x[3],x[4],x[13],x[9]+x[10],x[2]*fill,x[5],access,x[14],visible,x[21]]);
    }
    if(w.length>=259&&fill>=.6){
      const late=[x[2],x[4],x[13],x[10]+x[9],access,x[7],x[5],x[1],frac,
        space===2,x[22],soon===0,x[14],soon===1,visible,pressure*x[22],
        x[22]/(free+1),space<=3,visible*pressure,(len%2)*x[2],x[22]*visible,
        x[21],x[3],x[12],x[19]];
      z=add(z,234,late);
      if(w.length>=304&&fill<.9) z=add(z,279,late);
      if(w.length>=335&&p!==size&&body[p]<=first){
        if(fill>=.9) z+=add(0,304,pockets(p,tail,food,first,len,space,access,visible,soon));
        if(w.length>=361&&free<=12){
          const cut=first+1-eat, pair=separation(p,cut);
          let weak=0,strong=0,pinned=0;
          for(let j=0;j<8;j+=2){
            const q=nb[p*8+j];
            if(q===size||body[q]>=cut) continue;
            const gap=separation(q,cut);
            strong+=+(gap===2); weak+=+(gap>4); pinned+=+(q===food&&gap>2);
          }
          z+=add(0,335,[pair===2,pair<=4,space===1,strong,weak,x[7],
            x[22]/(free+1),x[22],space===2,pinned,x[22]*access,access*eat,
            access,soon===0,soon===1,visible,x[2],x[4],x[10],
            x[6]*(len%2),x[12],x[22]*visible,x[5],space/(free+1),eat,access*space/10]);
        }
        if(w.length>=392&&fill<.9) z+=add(0,361,pockets(p,tail,food,first,len,space,access,visible,soon));
        if(w.length===418&&free<=8) z+=add(0,392,vacancyStats(p,tail,food,first,len,space,access,visible));
      }
      const stall=Math.round(pressure*size);
      if(((w.length===2377||w.length>=6250)&&(stall>=12||free<=20))||
         (w.length===2379&&pressure>=w[2377]&&stall%w[2378]===0)){
        const f=choiceFeatures(z,p,tail,food,first,len,stall,soon,access,visible,space);
        if(w.length>=6250){pairs[a]=f;prior[a]=z;}
        else z+=choiceScore(f);
      }
    }
    return z;
  }

  function neural(head,tail,first,len,food,dir,stall) {
    const d0=dist(head,food);
    if(w.length>=178) components(head,first,food,dir);
    let best=-Infinity,choice=0;
    for(let a=0;a<3;a++){
      const d=(dir+turn[a])%8;
      let p=nb[head*8+d];
      const eat=p===food, cutoff=first+(!eat);
      // Different games check collision before or after the tail leaves.
      // Encode that rule in the danger input. All three logits still compete.
      x[0]=5*(p===size||body[p]>=(strictTail?first:cutoff));
      if(p===size) p=head;
      let sides=0, adj=0, diag=0, oldest=0;
      for(let k=0;k<5;k++){
        const q=nb[p*8+((d+k+6)%8)];
        if(q===size) continue;
        if(body[q]<cutoff) sides|=1<<k;
        else if(k%2) diag++;
        else {adj++; oldest=Math.max(oldest,(first+len-body[q])/len);}
      }
      const left=sides&1, front=(sides>>2)&1, right=(sides>>4)&1;
      const exits=left+front+right;
      x[1]=3*eat; x[2]=d0-dist(p,food); x[3]=+(row[p]===row[food]||col[p]===col[food]);
      x[4]=+(a!==0); x[5]=+(!wrap&&(row[p]===0||col[p]===0||row[p]===height-1||col[p]===n-1));
      x[6]=exits/3; x[7]=3*(exits===0); x[8]=+(exits===1);
      x[9]=2*(left&&right&&!front);
      x[10]=2*(Number(left&&front&&!(sides&2))+Number(right&&front&&!(sides&8)));
      x[11]=+(dist(p,tail)===1); x[12]=oldest; x[13]=adj/2; x[14]=diag/2;
      x[15]=+(nb[p*8+d]===size); x[16]=len/size; x[17]=stall/size;
      x[18]=d0/scale; x[19]=dist(p,tail)/scale; x[20]=front; x[21]=+(a===2); x[22]=+(p===tail); x[23]=1;
      let z=0;
      for(let j=0;j<7;j++){
        let v=0;
        for(let k=0;k<24;k++) v+=w[j*24+k]*x[k];
        if(!j) z=v; else if(v>0) z+=j<=3?v:-v;
      }
      if(w.length>=178) {
        const most=Math.max(1,x[24],x[25],x[26]), frac=x[24+a]/(size-len+1);
        const relative=x[24+a]/most, access=x[27+a];
        z=z+w[168]*access*4+w[169]*frac*2+w[170]*relative*3+w[171]*(relative<.5)*3
          +w[172]*(frac>=.98)+w[173]*x[1]*access+w[174]*x[1]*x[16]+w[175]*x[17]*x[2]
          +w[176]*x[1]*x[7]+w[177]*(most-x[24+a])/size;
        if(w.length>=208) z=residual(z,a,d,head,tail,food,first,len,access,frac);
      }
      if(z>best){best=z;choice=a;}
    }
    if(w.length>=6250&&len/size>=.6&&(stall>=12||size-len<=20)){
      const favorite=choice;
      best=-Infinity;
      for(let a=0;a<3;a++){
        const z=(a===favorite?w[6248]:contrast(pairs[a],pairs[favorite]))+w[6249]*prior[a];
        prior[a]=z;
        if(z>best){best=z;choice=a;}
      }
      if((w.length===12460&&size-len<=8)||(w.length===12461&&size-len<=w[12460])){
        const preferred=choice;
        best=-Infinity;
        for(let a=0;a<3;a++){
          const p=nb[head*8+(dir+turn[a])%8];
          pairs[a].push(...vacancyFeatures(head,tail,food,first,len,p));
        }
        for(let a=0;a<3;a++){
          const z=(a===preferred?w[12458]:finalValue(pairs[a],pairs[preferred]))+w[12459]*prior[a];
          if(z>best){best=z;choice=a;}
        }
      }
    }
    return choice;
  }

  const choose=model.neural?neural:forage;
  if(observationsOnly){
    if(!model.neural) throw Error('Expected a neural policy');
    // A single decision from an ordered, observed body. No simulator or RNG.
    return function decide(cells,food,stall,context){
      body.fill(0);
      // During a queued meal the new apple is not yet visible. A zero
      // displacement supplies no preferred food direction or eating bonus.
      const unseen=food===null && context?.unseenFood===true;
      if(!cells.length || (!unseen&&(!Number.isInteger(food)||food<0||food>=size)) ||
         !Number.isInteger(stall) || stall<0) throw Error('Invalid observation');
      let dir;
      for(let i=0;i<cells.length;i++){
        const p=cells[i];
        if(!Number.isInteger(p)||p<0||p>=size||body[p]||p===food)
          throw Error('Invalid occupied cell');
        if(i){
          const q=cells[i-1];
          if(dist(p,q)!==1) throw Error('Disconnected snake');
          dir=nb[q*8]===p?0:nb[q*8+2]===p?2:nb[q*8+4]===p?4:6;
        }
        body[p]=i+1;
      }
      // One-cell spawns have no neck from which to infer a heading.
      const heading=context?.heading;
      if(heading!==undefined){
        if(!Number.isInteger(heading)||heading<0||heading>3||
           (dir!==undefined&&dir!==2*heading)) throw Error('Inconsistent heading');
        dir=2*heading;
      }
      if(dir===undefined) throw Error('Missing heading');
      const head=cells[cells.length-1];
      return neural(head,cells[0],1,cells.length,unseen?head:food,dir,stall);
    };
  }
  return function game(seed,foodOrder,record){
    let head=Math.floor(n/2)*(n+1)-2, dir=2, first=1, len=3;
    body.fill(0); seen.fill(0); found=0;
    for(let j=0;j<3;j++) {ring[j]=head-2+j;body[ring[j]]=j+1;}
    let food=-1, lower=0, direct=0, early=0, stall=0, peak=0;
    for(let steps=1;steps<=size*(size-3);steps++){
      if(food===-1){
        let i=foodOrder[len-3];
        for(let p=0;p<size;p++) if(body[p]<first && i--===0){food=p;break;}
        lower=dist(head,food);
      }
      const a=choose(head,ring[(first-1)%size],first,len,food,dir,stall);
      // Trace only observable state. Playback never supplies an action.
      if(record) record(head,len,food,a);
      dir=(dir+turn[a])%8;
      head=nb[head*8+dir];
      let outcome=null;
      if(head===size||body[head]>first) {outcome='collision'; stall++;}
      else {
        ring[(steps+2)%size]=head; body[head]=steps+3;
        if(head===food) {
          len++; food=-1; direct+=(stall+1===lower); stall=0;
          if(len===53) early=steps;
          if(len===size) outcome='win';
        } else {
          first++;
          if(++stall===size) outcome='timeout';
        }
      }
      peak=Math.max(peak,stall);
      if(outcome){
        if(record) record(outcome==='collision'?null:head,len,food,null);
        return {model:model.name,size:n,seed,score:len-3,steps,outcome,max_stall:peak,direct,steps_to_50:early||null,overrides:0};
      }
    }
    throw Error('Step bound exceeded');
  };
}

if (typeof module!=='undefined') module.exports={geometry,makePlayer};
if (typeof require!=='undefined' && require.main===module){
  const fs = require('node:fs');
  const sample = require('./portable_rng');
  const {models,sizes,first,games}=JSON.parse(fs.readFileSync(0,'utf8'));
  for(const n of sizes) {
    const g=geometry(n);
    const samples=Array.from({length:games},(_,i)=>sample(first+i,n*n));
    for(const model of models){
      const game=makePlayer(g,model);
      for(let i=0;i<games;i++) console.log(JSON.stringify(game(first+i,samples[i])));
    }
  }
}
