import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';
import {BUNDLE,renderedCatalog,renderedEngine,exportRenderedScheme} from './rendered-catalog-v1.mjs';
import {createObserver,VERSION as observerVersion} from './rendered-ordered-observer-v1.mjs';
export async function createRenderedSimulation(){
    const data=renderedCatalog(),{simulate,PHYSICS_PROFILE,STOP_POLICY}=await renderedEngine();
    const profile=JSON.parse(readFileSync(resolve(root,'assets/data/platform-physics/search-f0p2-v0p75-r0p05-v1.json')));
    assert.equal(stable(profile.ball),stable(PHYSICS_PROFILE.recommended_ball));
    const environment={version:'rendered-platform-environment-v1',geometryFamily:'rendered',
        bundleManifestSHA256:sha(readFileSync(resolve(BUNDLE,'manifest.json'))),channelProofSHA256:data.proof.proofSHA256,
        nativeEngineSHA256:data.manifest.nativeEngineSHA256,physicsProfile:PHYSICS_PROFILE,profile,stopPolicy:STOP_POLICY,
        observerVersion,sourcePins:Object.fromEntries(['scripts/lib/rendered-catalog-v1.mjs','scripts/lib/rendered-simulation-v1.mjs','scripts/lib/rendered-ordered-observer-v1.mjs'].map(f=>[f,sha(readFileSync(resolve(root,f)))])),
        release:'platform-endpoint-based',qualification:'rendered-transfer-development-only'};
    const environmentHash=sha(stable(environment)),cache=new Map(),{WTrack,WCode}=data;
    function contextForCandidate(s){assert.equal(s.geometryFamily,'rendered');const scheme=exportRenderedScheme(s);
        const schemeHash=WCode.sha256(WCode.canonical(scheme)),sourceHash=sha(stable(s));return{scheme,schemeHash,sourceHash,environmentHash};}
    async function simulateCandidate(s,{candidateId=s.candidateId}={}){
        const context=contextForCandidate(s),scheme=context.scheme,check=WTrack.check(scheme),meshes=scheme.instances.map(i=>{
            const m=data.modelMap.get(scheme.definitions[i.definition_ref].model_id);assert(m);
            if(!cache.has(m.id)){const bytes=readFileSync(resolve(BUNDLE,'apps/web/public',m.mesh_url));assert.equal(sha(bytes),m.mesh_sha256);
                const f=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4),positions=[];for(let j=0;j<f.length;j+=6)positions.push(f[j],f[j+1],f[j+2]);cache.set(m.id,positions);}
            return{...i,positions:cache.get(m.id)};});
        const observer=createObserver(s,scheme.ball),trace=[],digest=createHash('sha256');let parameters;
        const simulation=await simulate(scheme,meshes,{start:WTrack.endpoint(scheme,scheme.start),finish:WTrack.endpoint(scheme,scheme.finish),route:check.route,connected:check.connected},()=>{},sample=>{
            if(sample.parameters)parameters=sample.parameters;const{parameters:ignored,...frame}=sample;trace.push(frame);digest.update(JSON.stringify(frame)+'\n');observer.observe(frame);});
        assert.equal(stable(parameters.gravity),'[0,0,-9.81]');assert.equal(simulation.time_step_s,1/240);assert.equal(stable(simulation.ball),stable(profile.ball));
        return{version:'rendered-platform-record-v1',candidateId,environment,environmentHash,sourceHash:context.sourceHash,
            physicalContextHash:sha(stable({environmentHash,sourceHash:context.sourceHash,schemeHash:context.schemeHash})),scheme,simulation,
            observation:observer.summarize(simulation),trace,parameters,stepSHA256:digest.digest('hex'),runStatus:'completed',executionError:null,trainingEligible:false};
    }
    return{...data,profile,environment,environmentHash,contextForCandidate,simulateCandidate};
}
