'use strict';
const {geometry}=require('../portable_game.js');
const {controller}=require('./adapter.cjs');
let decide;
require('node:readline').createInterface({input:process.stdin}).on('line',line=>{
  try{
    const data=JSON.parse(line);
    if(!decide){
      decide=controller(geometry(data.width,data.height,data.wrap),data.weights);
      console.log('{}');
    }else console.log(JSON.stringify(decide(data)));
  }catch(e){ console.log(JSON.stringify({error:e.message})); }
});
