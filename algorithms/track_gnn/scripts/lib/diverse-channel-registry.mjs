// A registry of existing, evidence-backed channels only. No new geometry or physics.
import {buildNonuniformPhysicalGraph} from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import {MODELS} from './physical-gnn-design.mjs';
import {sha,stable} from './relative-dataset-lineage.mjs';
export const REGISTRY_VERSION='diverse-static-existing-channels-v1';
export const angles=[0,Math.PI/2,Math.PI,-Math.PI/2];
export function existingChannelRegistry(args){
    const modes=[];
    for(const modelName of MODELS)for(const rotation of angles){
        const g=buildNonuniformPhysicalGraph({entities:[{instanceId:'prototype',modelName,col:0,row:0,layer:0,rotation}],
            inventory:{[modelName]:1},workspace:{cols:2,rows:2,layers:2}},args.evidence);
        for(const n of g.nodes){if(n.mode.geometryStatus!=='verified')throw Error('unverified registry channel');
            // Catalogue top modes may spell 270deg where the measured-channel ID
            // uses -90deg. Keep the actual prototype pose, not two spellings of it.
            modes.push(JSON.parse(JSON.stringify({...n.mode,rotation})));}
    }
    const body={version:REGISTRY_VERSION,modes};return{...body,SHA256:sha(stable(body))};
}
export const rotationIndex=r=>((Math.round(r/(Math.PI/2))%4)+4)%4;
export function posedNode(entity,mode){
    const world=p=>p&&({x:entity.col+.5+p.x,y:entity.layer+p.y,z:entity.row+.5+p.z}),
        input=world(mode.geometryPorts.input.point),output=world(mode.geometryPorts.output?.point)??null,
        key=p=>[p.x,p.y,p.z].map(v=>Number(v.toFixed(8))).join(',');
    return{entity,mode,input,output,physicalKey:entity.instanceId+':'+[key(input),output?key(output):'MK'].sort().join('|')};
}
// Comparison serialization only; the independent reference does not share search/pruning.
export function absoluteWalkKey(nodes){
    return stable(nodes.map(n=>[n.entity.modelName,n.entity.col,n.entity.row,n.entity.layer,rotationIndex(n.entity.rotation),
        n.input,n.output,n.mode.inputTravelDir,n.mode.outputDir??null]));
}
