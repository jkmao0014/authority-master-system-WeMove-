import {validatePose3dInput,webForwardModes,seedPortfolio,nativeKit,candidateStock,LIMITS} from './rendered-pose3d-web-search-v5.mjs';
import {alignedModes,appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy,POLICY_VERSION,POLICY} from './rendered-gravity-channel-policy-v1.mjs';
import {completeWithPlacedReceivers} from './rendered-placed-receiver-completion-v1.mjs';
import {createSearchSession,continueSharedFrontiers} from './rendered-resumable-pose3d-search-v1.mjs';

export {validatePose3dInput,webForwardModes,seedPortfolio,nativeKit,candidateStock,LIMITS};
export const VERSION='baseline-preserving-pose3d-continuation-v6';
export const CONTINUATION={baselineBudget:64,additionalPerLayer:2,maximumCandidatesPerLayer:6};

function legacyLayerSelection(rows){
 const chosen=[];
 if(rows.length){
  chosen.push(rows[0]);
  const largest=[...rows].sort((a,b)=>b.totalEntities-a.totalEntities||b.prediction.score-a.prediction.score||a.key.localeCompare(b.key))[0];
  if(largest.key!==rows[0].key)chosen.push(largest);
 }
 for(const distinct of [true,false])for(const candidate of rows){
  if(chosen.length>=LIMITS.candidatesPerLayer)break;
  if(chosen.some(row=>row.key===candidate.key)||distinct&&chosen.some(row=>row.totalEntities===candidate.totalEntities))continue;
  chosen.push(candidate);
 }
 return chosen;
}

export async function searchPose3dWeb(raw,{score,progress=()=>{}}){
 const input=validatePose3dInput(raw),modes=webForwardModes(),kit=nativeKit(raw),policy=createGravityPolicy();
 const seeds=[],trials=[];
 for(let layer=input.minimumLayers;layer<=input.maxLayers;layer++){
  const portfolio=seedPortfolio(raw,layer,modes);
  trials.push({...portfolio,roots:portfolio.roots.map(({state,...root})=>({...root,bodies:state.entities.length,models:state.entities.map(e=>e.model)}))});
  for(const[index,root]of portfolio.roots.entries())seeds.push({...root,index,layers:layer});
  progress({phase:'initial-layouts',layers:layer,roots:portfolio.roots.length});
 }
 let remainingBaseline=Math.min(input.budget,CONTINUATION.baselineBudget);
 const sessions=[];
 for(const[index,seed]of seeds.entries()){
  const area={cols:input.cols,rows:input.rows,maxLayers:seed.layers};
  let placedCompletionPops=0;
  const budget={expansions:input.budget,beam:input.beamWidth,...LIMITS,candidateLimit:LIMITS.candidatesPerSeed};
  const dependencies={
   align:(state,available)=>alignedModes(state,available).filter(p=>p.entity.center_mm[0]>=24&&p.entity.center_mm[0]<=input.cols*48-24&&p.entity.center_mm[1]<=-24&&p.entity.center_mm[1]>=-input.rows*48+24&&p.entity.center_mm[2]<=48*seed.layers-24),
   append:(state,proposal,available,limits)=>appendForwardVariants(state,proposal,available,limits).filter(child=>policy.joint(child.state.entities,state.visits.at(-1),proposal.visit).passed),
   finish:(state,currentKit)=>{
    const result=completeWithPlacedReceivers(state,currentKit,area,policy);
    placedCompletionPops+=result.pops;
    return result.candidate;
   }
  };
  const session=createSearchSession(seed.state,kit,modes,{arm:'gnn',score,budget,dependencies});
  const quota=Math.floor(remainingBaseline/(seeds.length-index));
  await session.advance(quota);
  remainingBaseline-=session.expanded();
  const baselineResult=await session.result();
  sessions.push({session,seed,baselineExpanded:session.expanded(),baselineKeys:new Set(session.candidateKeys()),
   baselineSelected:baselineResult.candidates.slice(0,LIMITS.candidatesPerSeed),completionPops:()=>placedCompletionPops});
  progress({phase:'baseline-root',layers:seed.layers,root:seed.index,expanded:session.expanded()});
 }
 const baselineExpanded=sessions.reduce((sum,row)=>sum+row.baselineExpanded,0);
 const continuation=input.budget>CONTINUATION.baselineBudget
  ?await continueSharedFrontiers(sessions.map(row=>row.session),input.budget-baselineExpanded)
  :{expanded:0,rounds:0,remaining:input.budget-baselineExpanded,activeFrontiers:sessions.filter(row=>row.session.hasFrontier()).length};
 progress({phase:'continuation-done',...continuation});
 const candidates=new Map(),baselineCandidates=new Map(),searches=[];
 for(const row of sessions){
  const result=await row.session.result();
  const convert=candidate=>({...candidate,layers:row.seed.layers,...candidateStock(candidate.candidate)});
  const original=row.baselineSelected;
  for(const candidate of original)if(!baselineCandidates.has(candidate.key))baselineCandidates.set(candidate.key,convert(candidate));
  for(const candidate of result.candidates)if(!candidates.has(candidate.key))candidates.set(candidate.key,convert(candidate));
  searches.push({layers:row.seed.layers,rootIndex:row.seed.index,rootKey:row.seed.key,baselineExpanded:row.baselineExpanded,
   baselineCandidateKeys:[...row.baselineKeys],placedCompletionPops:row.completionPops(),...result});
 }
 const entries=[],retention=[];
 for(let layer=input.minimumLayers;layer<=input.maxLayers;layer++){
  const original=[...baselineCandidates.values()].filter(candidate=>candidate.layers===layer).sort((a,b)=>b.prediction.score-a.prediction.score||a.key.localeCompare(b.key));
  const chosen=legacyLayerSelection(original),baselineKeys=chosen.map(candidate=>candidate.key);
  if(continuation.expanded){
   const additions=[...candidates.values()].filter(candidate=>candidate.layers===layer&&!baselineKeys.includes(candidate.key));
   const longest=[...additions].sort((a,b)=>b.staticLength_mm-a.staticLength_mm||b.prediction.score-a.prediction.score||a.key.localeCompare(b.key))[0];
   if(longest)chosen.push(longest);
   const largest=[...additions].filter(candidate=>!chosen.some(row=>row.key===candidate.key))
    .sort((a,b)=>b.functionalEntities-a.functionalEntities||b.totalEntities-a.totalEntities||b.staticLength_mm-a.staticLength_mm||a.key.localeCompare(b.key))[0];
   if(largest)chosen.push(largest);
  }
  entries.push(...chosen);
  retention.push({layers:layer,baselineKeys,retained:chosen.map(candidate=>candidate.key)});
 }
 return{version:VERSION,entries,searches,trials,retention,diagnostics:{version:VERSION,fromEmptyScene:true,teacherSeedsUsed:false,trainingExamplesUsedForPlanning:false,
  budget:input.budget,baselineBudget:Math.min(input.budget,CONTINUATION.baselineBudget),baselineExpanded,continuation,
  expanded:baselineExpanded+continuation.expanded,rootLayouts:seeds.length,rootSearches:seeds.length,
  layerCounts:Object.fromEntries([1,2,3,4].map(layer=>[layer,entries.filter(candidate=>candidate.layers===layer).length])),
  limits:{...LIMITS,...CONTINUATION},baselineCandidatesPreserved:true,allRoutesEnumerated:false,physicsRuns:0,stockTotal:16,
  placedCompletionPops:searches.reduce((sum,row)=>sum+row.placedCompletionPops,0),oneSolidSupportInStock:true,functionalBodiesMayBear:true,
  generatorPolicy:{version:POLICY_VERSION,settings:POLICY,checks:policy.stats},
  qualification:'The first64 node budget follows the prior sequential quotas. Extra budget resumes surviving frontiers round-robin. All prior retained candidates stay available, with at most two additional long/visited-body candidates per layer. Retained count and physical verification cost may increase. Static length and body use are coverage criteria. Actual completed moving time determines the comparison result.'}};
}
