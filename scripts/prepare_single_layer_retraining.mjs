import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync,gzipSync} from 'node:zlib';
import {staticRoute,curriculum} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {validatePose3dInput} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const read=file=>JSON.parse(readFileSync(file)),lines=file=>gunzipSync(readFileSync(file)).toString('utf8').trim().split('\n').filter(Boolean).map(JSON.parse);
const source='output/single-layer-actions/v1',directory=resolve('output/single-layer-retrain/v1/data');mkdirSync(directory,{recursive:true});
const audit=read(source+'/audit.json');assert(audit.passed);
const bank=read(source+'/state-bank.json'),protectedPrefixes=new Set(bank.protectedPrefixes),protectedFamilies=new Set(bank.protectedFamilies);
const baseline=read('output/gnn-all-actions/v1/report.json'),inventories=baseline.kits.map(kit=>validatePose3dInput(kit.input).nativeInventory);
const routes=[],catalog=new Map(),sourceFiles=[source+'/audit.json',source+'/state-bank.json',source+'/state-action-examples.jsonl.gz',
    source+'/observed-probe-outcomes.jsonl.gz',source+'/complete-plan-outcomes.jsonl.gz',source+'/reliable-time-ranking-pairs.jsonl.gz',source+'/leakage-components.json'];
function prefixes(input){return curriculum(input).steps.map(step=>physicalKey(step.state));}
function route(input,metadata){
    const prefixKeys=prefixes(input),physical=physicalKey(input);
    assert(input.entities.every(body=>body.center_mm[2]===24));
    const referenceAlias=protectedFamilies.has(metadata.family)||prefixKeys.some(key=>protectedPrefixes.has(key));
    routes.push({kind:'route',id:'route:'+routes.length,input,physical,family:metadata.family,prefixKeys,referenceAlias,
        source:metadata.source,y:metadata.y,time:metadata.time,classificationMask:metadata.y!=null,timeMask:metadata.y===1&&metadata.time!=null,
        totalBodies:input.entities.length,layers:1});
    if(metadata.y===1 &&input.entities.length>=10 &&!catalog.has(physical))catalog.set(physical,{physical,family:metadata.family,
        input,time_s:metadata.time,source:metadata.source,referenceAlias,totalBodies:input.entities.length});
}
for(const name of ['v2-batch','v3-batch']){
    const file='output/single-layer-long/'+name+'/report.json';sourceFiles.push(file);const report=read(file);assert(report.completed);
    for(const row of report.rows.filter(row=>row.qualification?.passed)){
        const input=staticRoute(row.entry.static,inventories[row.kit-1]);input.task.maxLayers=1;
        route(input,{family:row.familyKey,source:'long-pool:'+name,y:1,time:row.label.successfulEffectiveMotionTime_s});
    }
}
for(const example of lines(source+'/complete-plan-outcomes.jsonl.gz'))route(example.features.completeLayout,
    {family:example.familyKey,source:'controlled-probe:'+example.id,y:example.label.captureLabel,
        time:example.label.successfulTime_s??example.label.time_s??null});
assert.equal(catalog.size,273);
const outcomes=lines(source+'/observed-probe-outcomes.jsonl.gz'),byAction=new Map();
for(const row of outcomes){if(!byAction.has(row.inputKey))byAction.set(row.inputKey,[]);byAction.get(row.inputKey).push(row);}
const actions=lines(source+'/state-action-examples.jsonl.gz').map(example=>{
    const observed=(byAction.get(example.id)??[]).filter(row=>row.label.outcomeMask);
    const y=observed.length?observed.reduce((sum,row)=>sum+row.label.sampledCompletionCapture,0)/observed.length:null;
    assert(!protectedPrefixes.has(example.geometryStateKey));
    return {kind:'action',id:example.id,input:example.features,contextId:example.contextId,kit:example.kit,depth:example.prefixDepth,
        physical:'decision:'+example.geometryActionKey,family:example.sourceFamilyKey,stateKey:example.stateKey,
        geometryStateKey:example.geometryStateKey,sourcePhysical:example.sourceLayoutKey,sourceFamily:example.sourceFamilyKey,
        completionPhysicalKeys:observed.map(row=>row.completionPhysicalKey),
        componentId:example.leakageComponentId,y,time:example.targets.bestNewTime_s,
        classificationMask:y!=null,timeMask:example.targets.observedTimeRegressionMask,referenceAlias:false,
        labelMeaning:'Empirical fixed-probe-policy success frequency and best newly observed successful time. Not global action feasibility or optimal Q.',
        sourceWitnessExcluded:true,totalBodies:example.features.state.entities.length+example.features.action.newEntities.length,layers:1};
});
const pairs=lines(source+'/reliable-time-ranking-pairs.jsonl.gz');assert.equal(actions.length,192);assert.equal(pairs.length,81);
const physicsPins=bank.configKey?read(source+'/report.json').config.physicsPins:null;assert(physicsPins);
for(const [file,hash] of Object.entries(physicsPins))assert.equal(sha(readFileSync(file)),hash);
const samples=[...routes,...actions],spec={purpose:'Grouped single-layer development experiment; no model promotion',
    routeHeads:'Completed-layout outcome and observed successful time; long route witnesses supervise route heads only.',
    actionHeads:'Success frequency under the controlled short/long probe mixture and best successful new-probe time. No action-infeasibility labels.',
    ranking:'Only the81 prespecified same-state, three-clock-separated controlled-probe time comparisons. No teacher-only synthetic ranking pairs.',
    grouping:'Physical layout, entire path family, all exact physical prefixes, source layout/family, observed completion aliases, previous control components, and actual encoded feature aliases.',
    references:'Any component with a protected reference prefix/family is reserved, never fit or used to select a checkpoint.',
    featureCompatibility:'Raw tasks retain maxLayers1. Legacy encoder requires constant workspace capacity4; explicitly map this one field for both old and new models, and require all actual bodies/actions at ground z24. Search remains capped at one layer.',
    selection:'Fixed800 optimizer steps, three predetermined fresh seeds, final checkpoint; no early stopping or outcome-based seed selection.',
    seeds:[2026111901,2026111902,2026111903],steps:800,batchPerTask:24,rankBatch:32,hidden:32,rounds:2,
    learningRate:.001,weightDecay:.0001,gradientClip:2,rankWeight:.25,rankTemperature_s:.1,
    partitionSeed:'single-layer-group-split-20261119-v1',validationFraction:.25,independentTest:false,
    splitSelection:'Input-only component/sample counts; no target labels, times, pair outcomes or model scores are used.',
    physicsPins,runtimePin:sha(readFileSync('algorithms/track_gnn/runtime-manifest.json'))};
const config={spec,sourcePins:Object.fromEntries(sourceFiles.map(file=>[file,sha(readFileSync(file))])),
    preparerSHA256:sha(readFileSync('scripts/prepare_single_layer_retraining.mjs'))};
const writeGzip=(name,rows)=>writeFileSync(resolve(directory,name),gzipSync(rows.map(row=>JSON.stringify(row)).join('\n')+'\n'));
writeGzip('samples.jsonl.gz',samples);writeGzip('pairs.jsonl.gz',pairs);writeGzip('long-route-catalog.jsonl.gz',[...catalog.values()]);
writeFileSync(resolve(directory,'protocol.json'),JSON.stringify(config,null,2)+'\n');
console.log(JSON.stringify({longRoutes:catalog.size,routeObservations:routes.length,actionContexts:actions.length,
    pairs:pairs.length,protectedRouteObservations:routes.filter(row=>row.referenceAlias).length,directory}));
