import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {resolve} from 'node:path';
import {enumeratePrograms,createTopologySampler,programForPlan,VERSION} from './lib/single-layer-topology-sampler.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
const directory=resolve('output/single-layer-long/v3-coverage');mkdirSync(directory,{recursive:true});
const read=file=>JSON.parse(readFileSync(file));
const baseline=read('output/gnn-all-actions/v1/report.json'),prior=read('output/single-layer-long/v2-batch/report.json');
installExactQueryCache();
const sampler=createTopologySampler(baseline.kits[0].input,{samplingWeights:prior.config.samplingWeights});
// Freeze the entire reference-free twelve-body topology space BEFORE loading any reference layout.
const space=enumeratePrograms({totalBodies:12,cols:sampler.base.input.cols,rows:sampler.base.input.rows,capacity:sampler.capacity});
writeFileSync(resolve(directory,'reference-free-space.json'),JSON.stringify({...space,version:VERSION,programsSHA256:sha(stable(space.programs))}));
console.log(JSON.stringify({referenceFreePrograms:space.programs.length,nodes:space.nodes}));
const manual=read('output/gnn-user-route-audit/v1/declared-plan.json');
const known=JSON.parse(gunzipSync(readFileSync('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz'))).entry.static.plan;
assert.equal(pathFamily(manual,sampler.base.inventory),pathFamily(known,sampler.base.inventory));
const targetProgram=programForPlan(known),referenceFamily=pathFamily(known,sampler.base.inventory);
const prefixKey=(plan,n,inventory=sampler.base.inventory)=>{
    const visits=plan.visits.slice(0,n),ids=new Set(visits.map(v=>v.id));
    return physicalKey(staticRoute({plan:{...plan,visits,entities:plan.entities.filter(e=>ids.has(e.id))}},inventory));
};
const prefixes=known.visits.map((v,i)=>prefixKey(known,i+1));
let maximumExactPrefix=0,maximumShapePrefix=0,exactHits=0,shapeHits=0;
const prefixHistogram={},shapeHistogram={};
for(const row of prior.rows){
    const plan=row.entry.static.plan,program=programForPlan(plan);
    const inventory=validatePose3dInput(baseline.kits[row.kit-1].input).nativeInventory;
    let matched=0,shapeMatched=0;
    while(matched<Math.min(plan.visits.length,known.visits.length)&&prefixKey(plan,matched+1,inventory)===prefixes[matched])matched++;
    while(shapeMatched<Math.min(program.length,targetProgram.length)&&program[shapeMatched]===targetProgram[shapeMatched])shapeMatched++;
    maximumExactPrefix=Math.max(maximumExactPrefix,matched);maximumShapePrefix=Math.max(maximumShapePrefix,shapeMatched);
    prefixHistogram[matched]=(prefixHistogram[matched]??0)+1;shapeHistogram[shapeMatched]=(shapeHistogram[shapeMatched]??0)+1;
    if(physicalKey(staticRoute({plan},inventory))===physicalKey(staticRoute({plan:known},sampler.base.inventory)))exactHits++;
    if(pathFamily(plan,inventory)===referenceFamily)shapeHits++;
}
const index=space.programs.indexOf(targetProgram);
const report={version:VERSION,referenceProgram:targetProgram,referenceFamily,referenceBodies:known.entities.length,
    programsEnumerated:space.programs.length,referenceProgramIndex:index,referenceShapeInReferenceFreeSpace:index>=0,
    oldBatch:{candidates:prior.rows.length,exactHits,shapeHits,maximumExactPrefixBodies:maximumExactPrefix,
        maximumDirectionalPrefixBodies:maximumShapePrefix,prefixHistogram,shapeHistogram},
    scope:space.scope,sourcePins:{generator:sha(readFileSync('scripts/lib/single-layer-topology-sampler.mjs'))},
    independence:'Shape space was generated and written before reading manual/reference layouts. Shape membership is a coverage result, not an autonomous complete model/pose match or physics success.',
    manualReferenceUsedAsTrainingData:false};
writeFileSync(resolve(directory,'reference-audit.json'),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report));
