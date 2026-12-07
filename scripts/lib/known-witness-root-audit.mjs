import assert from 'node:assert/strict';
import {physicalKey} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';

// Inputs are release-centred curriculum inputs, not raw platform instances.
// Physical identity ignores native IDs and global yaw, but retains body pose,
// input/output locations and normals. Merely matching the model number is unsafe.
export function prefixInput(input, count) {
    assert(Number.isInteger(count)&&count>0&&count<=input.visits.length);
    const visits=input.visits.slice(0,count),ids=new Set(visits.map(visit=>visit.entityId));
    const entities=input.entities.filter(entity=>ids.has(entity.id));
    assert.equal(entities.length,ids.size);
    return {...input,task:{...input.task},entities,visits};
}
export const rootFingerprint=input=>physicalKey(prefixInput(input,1));
export function auditRootCoverage(witnesses,rootInputs) {
    const rootKeys=rootInputs.map(rootFingerprint);
    return witnesses.map(row=>({...row,rootFingerprint:rootFingerprint(row.input),
        matchingRootIndices:rootKeys.flatMap((key,index)=>key===rootFingerprint(row.input)?[index]:[])}));
}
