import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {resolve} from 'node:path';
import {createTopologySampler,enumeratePrograms,programForPlan} from './lib/single-layer-topology-sampler.mjs';
import {pathFamily} from './lib/single-layer-long-sampler.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {physicalKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-physical-key-v1.mjs';
import {sha,stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {qualifyClocks} from './lib/single-layer-clock-check.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
const directory=resolve('output/single-layer-long/v3-coverage/blind-search');
const read=file=>JSON.parse(readFileSync(file)),unpack=file=>JSON.parse(gunzipSync(readFileSync(file)));
const report=read(resolve(directory,'report.json')),prior=read('output/single-layer-long/v2-batch/report.json');
assert(report.completed&&report.found);const {protocol,found}=report;
assert.equal(sha(readFileSync(resolve(directory,'generator-snapshot.mjs'))),protocol.sourceSHA256);
assert.equal(sha(readFileSync('scripts/lib/single-layer-topology-sampler.mjs')),protocol.sourceSHA256);
installExactQueryCache();const sampler=createTopologySampler(protocol.input,{samplingWeights:prior.config.samplingWeights});
const space=enumeratePrograms({totalBodies:12,capacity:sampler.capacity,cols:sampler.base.input.cols,rows:sampler.base.input.rows});
assert.equal(sha(stable(space.programs)),protocol.spaceSHA256);
assert.equal(space.programs[found.programIndex],found.program);assert.equal(found.shapesExamined,found.programIndex+1);
assert.equal(found.seed,Number.parseInt(sha(protocol.seedPrefix+':'+found.programIndex).slice(0,8),16));
const regenerated=sampler.fill(space.programs[found.programIndex],{seed:found.seed});assert(regenerated.candidate);
const raw=unpack(found.physics.file),reference=unpack('output/gnn-fair-root-search/v1/manual-auto-root-reference.json.gz').entry.static.plan;
assert.equal(regenerated.physicalKey,physicalKey(staticRoute(raw.entry.static,sampler.base.inventory)));
assert.equal(regenerated.familyKey,pathFamily(reference,sampler.base.inventory));assert.equal(programForPlan(regenerated.candidate.plan),programForPlan(reference));
assert.equal(found.exactPhysicalModelPoseMatch,regenerated.physicalKey===physicalKey(staticRoute({plan:reference},sampler.base.inventory)));
assert(raw.productionParity.passed&&goodQuality(raw.quality)&&raw.label.status==='success');
const probes=[1920,7680].map(hz=>unpack(found.physics.file.replace('.json.gz','-clock-'+hz+'.json.gz')));
assert.deepEqual(qualifyClocks(raw,probes),found.physics.qualification);assert(found.physics.qualification.passed);
for(const [file,hash] of Object.entries(protocol.physicsPins))assert.equal(sha(readFileSync(file)),hash);
const result={passed:true,generatorSourceAndSnapshotMatch:true,referenceFreeShapeStreamDigestMatch:true,
    candidateRecreatedUsingOnlyFixedStreamIndexAndSeed:true,entirePathFamilyMatch:true,
    exactModelsAndPosesMatch:found.exactPhysicalModelPoseMatch,threeClockQualification:true,
    stepsExamined:found.shapesExamined,defaultTime_s:raw.label.successfulEffectiveMotionTime_s,
    dataRole:'held-out benchmark only; absent from both training sample collections'};
writeFileSync(resolve(directory,'audit.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
