import {readFile,writeFile,mkdir,access} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {realpathSync} from 'node:fs';
const root=resolve(import.meta.dirname,'..');
export const sha=value=>createHash('sha256').update(value).digest('hex');
export const familyKey=d=>JSON.stringify({space:[d.cols,d.rows].sort((a,b)=>a-b),straight:d.s,turns:[d.a,d.b].sort((a,b)=>a-b),range:[6,12]});
export function buildTasks(){
 const definitions=[
  [6,6,9,4,2],[6,7,7,4,3],[7,7,11,3,2],[7,8,5,5,4],
  [8,8,14,3,3],[6,8,8,5,2],[7,9,10,4,4],[8,9,6,7,3],
  [9,9,13,5,2],[6,9,4,6,5],[8,10,9,6,4],[9,10,15,4,3]
 ].map(([cols,rows,s,a,b])=>({cols,rows,s,a,b}));
 const families=definitions.map(d=>({...d,taskFamilyId:sha(familyKey(d)),splitOrder:sha('20261018:'+familyKey(d))})).sort((a,b)=>a.splitOrder.localeCompare(b.splitOrder));
 return families.flatMap((d,i)=>[0,1,2].map(v=>{
  const definition={inventory:{'2.glb':d.s,'5.glb':d.a,'6.glb':d.b,'MK.glb':1},workspace:{gridCols:d.cols,gridRows:d.rows,gridCount:d.cols,minLayer:0,maxLayer:2},minRouteLength:6,maxRouteLength:12,
   startCell:{col:v===2?2:1,row:v===1?2:1,layer:0},startOutputDirection:v};
  return {...definition,taskId:'range-v2-'+sha(JSON.stringify(definition)).slice(0,24),taskFamilyId:d.taskFamilyId,split:i<8?'train':'validation',taskSeed:20261018+i*3+v,variantIndex:v};
 }));
}
export async function register(){
 const out=resolve(root,'ml/data/phase6-ideal-range-tasks/v2');
 try{await access(out);throw new Error('output-exists');}catch(e){if(e.code!=='ENOENT')throw e;}
 const oldDir=resolve(root,'ml/data/phase6-ideal-range-length-pilot/v1');const old=JSON.parse(await readFile(resolve(oldDir,'protocol.json'),'utf8'));
 const tasks=buildTasks();const oldKeys=new Set(old.tasks.map(t=>familyKey({cols:t.workspace.gridCols,rows:t.workspace.gridRows,s:t.inventory['2.glb'],a:t.inventory['5.glb'],b:t.inventory['6.glb']})));
 for(const t of tasks)if(oldKeys.has(familyKey({cols:t.workspace.gridCols,rows:t.workspace.gridRows,s:t.inventory['2.glb'],a:t.inventory['5.glb'],b:t.inventory['6.glb']})))throw new Error('old-task-family-reused');
 const oldSamples=(await readFile(resolve(oldDir,'samples.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
 const protectedOldValidationLineages=[...new Set(oldSamples.filter(r=>r.split==='validation').map(r=>r.prefixLineageId))].sort();
 const files=['scripts/register-ideal-range-tasks-v2.mjs','scripts/lib/ideal-range-length.mjs','scripts/pilot-ideal-length-labels.mjs','assets/vendor/motion-design/IdealPrefixFeasibility.js','assets/vendor/motion-design/FreeDurationPlanner.js','assets/vendor/motion-design/IdealTrackPath.js'];
 const protocol={version:'ideal-range-tasks-v2',rootSeed:20261018,tasks,taskCount:36,trainTasks:24,validationTasks:12,trainFamilies:8,validationFamilies:4,
  familyDefinition:'inventory with mirrored-turn canonicalization plus rotation-canonical workspace and length range',splitRule:'seeded-family-hash order; first8 train, last4 validation; all variants inherit family',
  samplingBudget:10000,maxPrefixesPerTask:100,proofBudget:2000,expectedMaximumRawSamples:3600,
  samplingRule:'depth-round-robin deterministic DFS before labels; no model or label selection',
  leakagePolicy:['quarantine all cross-split D4 prefix occurrences','quarantine new train occurrences of protected v1 validation prefix lineages','retain raw rows and masks; no old labels copied'],
  protectedOldValidationLineages,oldProtocolHash:sha(await readFile(resolve(oldDir,'protocol.json'))),oldSamplesHash:sha(await readFile(resolve(oldDir,'samples.jsonl'))),
  scope:['2.glb','5.glb','6.glb','MK.glb'],testTasks:0,testLabelsGenerated:0,labelsGenerated:0,trainingStarted:false,formalTrainingEligible:false,
  generationGate:'verify protocol and source hashes; enforce both lineage quarantines before graph conversion; report unknown budget labels honestly',
  qualityGate:'report per-task class and exact-length diversity; no post-label task replacement or split changes',
  codeHashes:Object.fromEntries(await Promise.all(files.map(async f=>[f,sha(await readFile(resolve(root,f)))])))};
 await mkdir(out,{recursive:true});await writeFile(resolve(out,'protocol.json'),JSON.stringify(protocol,null,2)+'\n');
 await writeFile(resolve(out,'manifest.json'),JSON.stringify({files:{'protocol.json':sha(await readFile(resolve(out,'protocol.json')))}},null,2)+'\n');
 console.log(JSON.stringify({tasks:36,trainTasks:24,validationTasks:12,protectedOldValidationLineages:protectedOldValidationLineages.length,labelsGenerated:0},null,2));
}
if(process.argv[1]&&import.meta.url===pathToFileURL(realpathSync(resolve(process.argv[1]))).href)await register();
