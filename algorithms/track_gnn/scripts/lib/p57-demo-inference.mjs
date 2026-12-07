// Exact P56 feature schema and P57 selected forward pass; no surrogate rules.
const MODELS=['<UNK>',...Array.from({length:9},(_,i)=>`${i+2}.glb`),'MK.glb'];
const DIRS=[[1,0],[0,1],[-1,0],[0,-1]];
const hot=(v,list)=>list.map(x=>Number(x===v));
export function encodePrefix(task,nodes){
  if(!nodes.length||nodes.some(n=>n.modelName==='MK.glb'||!MODELS.includes(n.modelName)))throw Error('GNN只评分非终点静态前缀');
  const first=nodes[0],occupied=new Set(nodes.map(n=>`${n.col},${n.row},${n.layer}`)),w=task.workspace;
  const state=(c,r,y)=>[Number(c>=0&&c<w.gridCols&&r>=0&&r<w.gridRows&&y>=w.minLayer&&y<=w.maxLayer),Number(occupied.has(`${c},${r},${y}`))];
  const nodeFeatures=nodes.map((n,i)=>[...hot(n.modelName,MODELS),n.col/14,n.row/14,n.layer/2,(n.col-first.col)/14,(n.row-first.row)/14,(n.layer-first.layer)/2,
    Math.sin(n.rotation),Math.cos(n.rotation),...hot(n.mode.inputTravelDir,[0,1,2,3]),...hot(n.mode.outputDir,[0,1,2,3]),
    n.mode.geometryPorts.input.point.y,n.mode.geometryPorts.output.point.y,Number(i===0),i/Math.max(1,task.routeLength-1),nodes.length/12,
    ...DIRS.flatMap(([dc,dr])=>state(n.col+dc,n.row+dr,n.layer))]);
  const edgeIndex=[],edgeFeatures=[];
  for(let i=0;i<nodes.length-1;i++){edgeIndex.push([i,i+1]);edgeFeatures.push([0,0,0,1,1,0,nodes[i+1].col-nodes[i].col,nodes[i+1].row-nodes[i].row]);}
  for(let i=0;i<nodes.length;i++)for(let j=0;j<nodes.length;j++){
    const a=nodes[i],b=nodes[j],dc=b.col-a.col,dr=b.row-a.row;
    if(Math.abs(i-j)>1&&a.layer===b.layer&&Math.abs(dc)+Math.abs(dr)===1){edgeIndex.push([i,j]);edgeFeatures.push([0,0,0,0,0,1,dc,dr]);}
  }
  const last=nodes.at(-1),[dc,dr]=DIRS[last.mode.outputDir],models=MODELS.slice(1);
  const globalFeatures=[...models.map(m=>task.inventory[m]/30),...models.map(m=>(task.inventory[m]-nodes.filter(n=>n.modelName===m).length)/30),
    w.gridCols/14,w.gridRows/14,w.maxLayer/2,task.routeLength/12,nodes.length/12,...[1,2,3].flatMap(step=>state(last.col+dc*step,last.row+dr*step,last.layer))];
  return {nodeFeatures,edgeIndex,edgeFeatures,globalFeatures};
}
function linear(x,w,b){return w.map((row,i)=>row.reduce((sum,value,j)=>sum+value*x[j],b[i]));}
const relu=x=>x.map(v=>Math.max(0,v));
export function inferGraph(graph,bundle){
  if(bundle.version!=='p57-demo-weights-v1'||graph.nodeFeatures.some(n=>n.length!==40)||graph.edgeFeatures.some(e=>e.length!==8)||graph.globalFeatures.length!==31)throw Error('模型/特征版本不匹配');
  const W=bundle.weights,L=(x,name)=>linear(x,W[name+'.weight'],W[name+'.bias']);
  let h=graph.nodeFeatures.map(x=>relu(L(x,'encoder')));
  for(let layer=0;layer<2;layer++){
    const agg=h.map(()=>Array(32).fill(0));
    graph.edgeIndex.forEach(([from,to],i)=>{const msg=relu(L([...h[from],...graph.edgeFeatures[i]],`messages.${layer}`));msg.forEach((v,j)=>agg[to][j]+=v);});
    h=h.map((x,i)=>relu(L([...x,...agg[i]],`updates.${layer}`)));
  }
  const mean=Array.from({length:32},(_,j)=>h.reduce((s,x)=>s+x[j],0)/h.length);
  const logits=L(relu(L([...mean,...h.at(-1),...graph.globalFeatures],'head.0')),'head.2');
  if(!logits.every(Number.isFinite))throw Error('GNN输出非有限值');
  return {logit:logits[0],probability:1/(1+Math.exp(-logits[0]))};
}
