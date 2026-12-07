import {expandMultiPrefix,multiPrefixStateId,prefixModes,PREFIX_MODELS} from '../../assets/vendor/motion-design/IdealMultiModelPrefix.js';
export function createExpansionCache(task,budget,auxFraction=.25){
 const cache=new Map();const stats={charged:0,mainCharged:0,auxCharged:0,cacheHits:0,auxSkipped:0,mainBudgetHit:false,auxLimit:Math.floor(budget*auxFraction)};
 function expand(seq,kind='main'){
  const key=multiPrefixStateId(task,seq);if(cache.has(key)){stats.cacheHits++;return cache.get(key);}
  // Reserve a complete expansion before caching; partial results are never cached.
  const last=seq.at(-1),final=seq.length+1===task.routeLength;
  const estimate=seq.length>=task.routeLength||last.modelName==='MK.glb'?0:(final?['MK.glb']:PREFIX_MODELS.slice(0,-1)).reduce((sum,m)=>sum+prefixModes[m].filter(mode=>mode.inputTravelDir===last.mode.outputDir).length,0);
  if(stats.charged+estimate>budget||(kind==='aux'&&stats.auxCharged+estimate>stats.auxLimit)){
   if(kind==='aux')stats.auxSkipped++;else stats.mainBudgetHit=true;return null;
  }
  let charged=0;const children=expandMultiPrefix(task,seq,()=>{charged++;return true;});stats.charged+=charged;stats[kind==='aux'?'auxCharged':'mainCharged']+=charged;cache.set(key,children);return children;
 }
 return {expand,stats};
}
export function extraFeatures(row,children){
 const w=row.workspace,n=row.nodes.at(-1),occupied=new Set(row.nodes.map(n=>n.col+','+n.row));
 const grid=Array.from({length:196},(_,i)=>i%14>=w.gridCols||Math.floor(i/14)>=w.gridRows?-1:+occupied.has(i%14+','+Math.floor(i/14)));
 const distance=[w.gridCols-1-n.col,w.gridRows-1-n.row,n.col,n.row].map(x=>x/14),blocked=[[1,0],[0,1],[-1,0],[0,-1]].map(([x,y])=>+(n.col+x<0||n.row+y<0||n.col+x>=w.gridCols||n.row+y>=w.gridRows||occupied.has(n.col+x+','+(n.row+y))));
 const models=new Set(children.map(s=>s.at(-1).modelName));return [...grid,(row.targetRouteLength-row.nodes.length)/12,...distance,...blocked,...PREFIX_MODELS.map(m=>+models.has(m))];
}
