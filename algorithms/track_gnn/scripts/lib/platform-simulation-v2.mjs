// Uses the exact versioned module installed into the real platform. No physics text patches.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { PROJECT_ROOT as root, sha, stable, createPlatformSimulation } from './platform-simulation.mjs';
import { createObserver, VERSION as observerVersion } from './wemove-ordered-observer.mjs';
const MANIFEST='94b31ac09cb889437584e403a3ac807003a5642238e5928582101a508cb97c49';
const read=f=>JSON.parse(readFileSync(f));
export async function createUnifiedPlatformSimulation(){
    const profile=read(resolve(root,'assets/data/platform-physics/search-f0p2-v0p75-r0p05-v1.json'));
    const builder=await createPlatformSimulation({profile}),bundleRoot=resolve(root,'assets/vendor/wemove-physics/v2');
    assert.equal(sha(readFileSync(resolve(bundleRoot,'manifest.json'))),MANIFEST);
    const manifest=read(resolve(bundleRoot,'manifest.json'));
    for(const[f,h]of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(bundleRoot,f))),h.sha256);
    const engine=resolve(bundleRoot,'apps/web/public/vendor/marble-sim.mjs');
    const {simulate,PHYSICS_PROFILE,STOP_POLICY}=await import(pathToFileURL(engine).href);
    assert.equal(stable(PHYSICS_PROFILE),stable(manifest.physicsProfile));assert.equal(stable(profile.ball),stable(PHYSICS_PROFILE.recommended_ball));
    const environment={version:'shared-platform-training-environment-v2',bundleManifestSHA256:MANIFEST,profile,
        nativeEngineSHA256:sha(readFileSync(engine)),physicsProfile:PHYSICS_PROFILE,builderEnvironmentHash:builder.environmentHash,
        runtimeSHA256:sha(readFileSync(resolve(root,'scripts/lib/platform-simulation-v2.mjs'))),observerVersion,
        observerSHA256:sha(readFileSync(resolve(root,'scripts/lib/wemove-ordered-observer.mjs'))),release:'platform-endpoint-based',
        stopPolicy:STOP_POLICY,units:{dynamics:'m,Z-up',replay:'48mm cells,Y-up'},qualification:'frozen-physics-exposed-development-labels'};
    const environmentHash=sha(stable(environment)),cache=new Map();
    const {WTrack}=createRequire(import.meta.url)(resolve(bundleRoot,'packages/compiled/core.cjs'));
    function contextForCandidate(s,options){const c=builder.contextForCandidate(s,options);
        return {...c,environmentHash,physicalContextHash:sha(stable({environmentHash,schemeHash:c.schemeHash??sha(stable(c.scheme)),candidateId:c.candidateId,sourceHash:c.sourceHash}))};}
    async function simulateCandidate(s,{candidateId}={}){
        s=structuredClone(s);candidateId??=s.candidateId??'candidate-'+sha(stable(s)).slice(0,24);
        const context=contextForCandidate(s,{candidateId}),scheme=context.scheme,geometry=WTrack.check(scheme);
        const meshes=scheme.instances.map(i=>{const m=WTrack.model(scheme.definitions[i.definition_ref].model_id);
            if(!cache.has(m.id)){const bytes=readFileSync(resolve(bundleRoot,'apps/web/public',m.mesh_url));assert.equal(sha(bytes),m.mesh_sha256);
                const f=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4),p=[];for(let j=0;j<f.length;j+=6)p.push(f[j],f[j+1],f[j+2]);cache.set(m.id,p);}
            return {...i,positions:cache.get(m.id)};});
        const observer=createObserver(s,scheme.ball),trace=[],digest=createHash('sha256');let parameters;
        const simulation=await simulate(scheme,meshes,{start:WTrack.endpoint(scheme,scheme.start),finish:WTrack.endpoint(scheme,scheme.finish),route:geometry.route,connected:geometry.connected},()=>{},sample=>{
            if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...f}=sample;trace.push(f);digest.update(JSON.stringify(f)+'\n');observer.observe(f);});
        assert.equal(simulation.physics_profile_id,PHYSICS_PROFILE.id);assert.equal(simulation.time_step_s,1/240);assert.equal(stable(simulation.ball),stable(profile.ball));
        assert.equal(stable(parameters.gravity),'[0,0,-9.81]');assert.equal(parameters.iterations,8);assert.equal(parameters.erp,0.43990087509155273);
        const observation=observer.summarize(simulation);
        return{version:'shared-platform-labeled-record-v2',candidateId,environment,environmentHash,physicalContextHash:context.physicalContextHash,sourceHash:context.sourceHash,
            scheme,simulation,observation,trace,parameters,stepSHA256:digest.digest('hex'),runStatus:'completed',executionError:null,
            trainingEligible:false,formalTrainingEligible:false};
    }
    return{environment,environmentHash,profile,bundleRoot,manifest,contextForCandidate,simulateCandidate};
}
