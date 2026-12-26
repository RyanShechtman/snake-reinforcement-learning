// Reproduce NumPy default_rng(seed).integers(emptyCellCount) for small Snake
// boards and integer seeds in [0, 2^32). All arithmetic is local, offline.
'use strict';
function draws(seed, area) {
  if (!Number.isInteger(seed) || seed < 0 || seed >= 2**32) throw Error('Invalid seed');
  const pool = new Uint32Array(4);
  let h = 0x43b0d7e5;
  function hash(x, m) {
    x ^= h;
    h = Math.imul(h, m);
    x = Math.imul(x, h);
    return x ^ (x >>> 16);
  }
  for(let i=0; i<4; ++i) pool[i] = hash(i===0 ? seed : 0, 0x931e8875);
  for(let i=0; i<4; ++i) for(let j=0; j<4; ++j) if(i!==j) {
    const v = Math.imul(0xca01f9dd,pool[j])-Math.imul(0x4973f715,hash(pool[i],0x931e8875));
    pool[j] = v ^ (v >>> 16);
  }
  h = 0x8b51f9dd;
  const word = Array.from({length:8},(_,i)=>BigInt(hash(pool[i%4],0x58f38ded)>>>0));
  function pair(i) { return word[i] | (word[i+1]<<32n); }
  const init = (pair(0)<<64n) | pair(2);
  const inc = BigInt.asUintN(128,(((pair(4)<<64n)|pair(6))<<1n)|1n);
  const mult = 47026247687942121848144207491837523525n;
  let state = BigInt.asUintN(128,(inc+init)*mult+inc);
  let spare = null;
  function next() {
    if(spare!==null) { const v=spare; spare=null; return v; }
    state = BigInt.asUintN(128,state*mult+inc);
    const x = BigInt.asUintN(64,(state>>64n)^state);
    const rot = state>>122n;
    const v = BigInt.asUintN(64,(x>>rot)|(x<<(64n-rot)));
    spare = Number(v>>32n);
    return Number(v&0xffffffffn);
  }
  const out = new Int32Array(area-3);
  for(let m=area-3; m>1; --m) {
    let z;
    do { z=next()*m; } while((z>>>0)<(2**32 % m));
    out[area-3-m]=Math.floor(z/2**32);
  }
  return out;
}
if (typeof module!=='undefined') module.exports = draws;
