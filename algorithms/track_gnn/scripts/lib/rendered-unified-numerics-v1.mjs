import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';
import {COMPLETION_BUNDLE,completionManifest} from './rendered-completion-engine-v1.mjs';import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
export const NUMERICS_VERSION='rendered-unified-numerics-v1';
export const NUMERICS=Object.freeze({id:NUMERICS_VERSION,solver_frequency_hz:3840,solver_substeps:16,observation_frequency_hz:240,solver_iterations:8,prediction_distance_m:.002,internal_edges_flags:152,coordinate_rebase:false});
export function unifiedNumericsCode(){
 completionManifest();let code=readFileSync(resolve(COMPLETION_BUNDLE,'marble-sim.mjs'),'utf8').replaceAll('\r\n','\n');
 const once=(a,b)=>{assert.equal(code.split(a).length,2,a);code=code.replace(a,b);};
 const original=JSON.parse(code.match(/export const PHYSICS_PROFILE = Object.freeze\((.*)\);/)[1]),profile={...original,id:NUMERICS_VERSION,time_step_s:1/3840,observation_time_step_s:1/240,solver_substeps:16,internal_edges_scope:'all-static-triangle-meshes',...NUMERICS};
 once('Object.freeze('+JSON.stringify(original)+')','Object.freeze('+JSON.stringify(profile)+')');
 once('world.timestep = 1 / 240;','world.timestep = PHYSICS_PROFILE.time_step_s;');
 once('PHYSICS_PROFILE.internal_edges_models.includes(scheme.definitions[item.definition_ref]?.model_id) ? PHYSICS_PROFILE.internal_edges_flags : 0','PHYSICS_PROFILE.internal_edges_flags');
 once('world.step(); elapsed = (step + 1) / 240;','for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;');
 once("engine_revision: 'marble-physics@5-basin-completion'","engine_revision: 'marble-physics@6-unified-numerics'");
 once('time_step_s: 1 / 240, gravity_mps2:','time_step_s: PHYSICS_PROFILE.time_step_s, observation_time_step_s: 1 / 240, solver_substeps: PHYSICS_PROFILE.solver_substeps, gravity_mps2:');
 return code;
}
export async function unifiedNumericsEngine(){
 const base=resolve(root,'assets/vendor/wemove-numerics/v1'),manifest=JSON.parse(readFileSync(resolve(base,'manifest.json')));
 for(const[f,h]of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(base,f))),h,f);
 assert.equal(sha(Buffer.from(unifiedNumericsCode())),manifest.files['marble-sim.mjs']);assert.equal(manifest.parentEngineSHA256,completionManifest().nativeEngineSHA256);
 return import(pathToFileURL(resolve(base,'marble-sim.mjs')).href);
}
