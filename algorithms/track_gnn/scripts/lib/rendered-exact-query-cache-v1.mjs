// Exact scalar memoization only; no coordinate rounding, geometry or tolerance changes.
import assert from 'node:assert/strict';
import {modelQuery} from './rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
export function exactMemo(fn,limit=75000){
 const cache=new Map(),counts={calls:0,hits:0,misses:0,clears:0};
 const key=p=>p.map(x=>{assert(Number.isFinite(x));return Object.is(x,-0)?'-0':String(x);}).join(',');
 const wrapped=p=>{counts.calls++;const k=key(p);if(cache.has(k)){counts.hits++;return cache.get(k);}counts.misses++;const v=fn(p);if(cache.size>=limit){cache.clear();counts.clears++;}cache.set(k,v);return v;};
 return{wrapped,counts,clear:()=>cache.clear()};
}
let installed;
export function installExactQueryCache(){
 if(installed)return installed;const rows=[];
 for(const m of renderedCatalog().catalog.models){const q=modelQuery(m.name).query;
  for(const name of ['distance','inside']){const original=q[name],memo=exactMemo(original,name==='distance'?250000:5000);q[name]=memo.wrapped;rows.push({model:m.name,name,original,memo,query:q});}}
 installed={version:'exact-IEEE-number-coordinate-memo-v1',stats:()=>rows.map(r=>({model:r.model,name:r.name,...r.memo.counts})),
  verify(points){for(const r of rows)for(const p of points)assert.equal(r.query[r.name](p),r.original(p));return true;}};
 return installed;
}
