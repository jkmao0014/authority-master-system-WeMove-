import { randomUUID } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import * as bullet from '../../../../packages/marble-physics/bullet.mjs';
import { measureNaturalDrop } from './two-layer-natural-drop-physics.mjs';
import { measureReuseDrop } from './rendered-reuse-drop-observer-v1.mjs';
import { simulatePose3dBullet } from './rendered-pose3d-live-physics-v1.mjs';
import { bestMeasuredCandidate } from './physical-candidate-choice-v1.mjs';
import { measureGravity } from './gravity-start-search-v1.mjs';
import { PROJECT_ROOT as root } from './platform-simulation.mjs';

const prepare = createRequire(import.meta.url)('../../../../services/geometry-worker/prepare-simulation.cjs');

export async function compareBullet(round, loadScheme, signal) {
    const outcomes = new Array(round.entries.length);
    let next = 0;
    async function work() {
        while (next < outcomes.length) {
            signal.throwIfAborted();
            const i = next++, entry = round.entries[i];
            const {totalEntities, functionalEntities, supportEntities, actualLayers, layers} = entry.prediction;
            const row = {candidateId: entry.candidateId, totalEntities, functionalEntities, supportEntities,
                layers: actualLayers ?? layers};
            let status, reason, time;
            try {
                const data = entry.static;
                const flight = data.flight || data.flights?.length;
                if (data.gravityStart) {
                    ({status,reason,time_s:time}=await measureGravity(data,{additionalLandingIds:data.flight?.to?[data.flight.to]:[]}));
                } else if (flight && data.plan?.visits && /reuse/.test(entry.prediction.searchMethod ?? '')) {
                    const {label} = await measureReuseDrop(entry);
                    ({status, reason, captureTime_s: time} = label);
                } else if (flight && data.order) {
                    const observation = await measureNaturalDrop(data, bullet);
                    status = observation.passed ? 'success' : observation.termination === 'safety_limit' ? 'censored' : 'failure';
                    reason = observation.passed ? 'ordered-natural-drop-to-MK' :
                        observation.reached ? 'planned-route-incomplete' : observation.termination;
                    time = observation.time_s;
                } else if (data.plan?.visits?.length && data.scheme) {
                    const result = await simulatePose3dBullet(entry);
                    ({status, reason, captureTime_s: time} = result.label);
                } else {
                    const {scheme, meshes, endpoints} = prepare(data.scheme ?? await loadScheme(entry));
                    const run = await bullet.simulate(scheme, meshes, endpoints);
                    const beforeGround = !run.first_ground_contact || run.goal_reached_at_s < run.first_ground_contact.t;
                    status = run.reached && beforeGround ? 'success' :
                        run.outcome === 'safety_limit' ? 'censored' : 'failure';
                    reason = status === 'success' ? 'platform-goal-observed' : run.outcome;
                    time = run.goal_reached_at_s;
                }
            } catch (error) {
                status = 'execution-error';
                reason = error.message;
            }
            const passed = status === 'success';
            const classificationMask = passed || status === 'failure';
            outcomes[i] = {...row, label: {status, reason, classificationMask,
                captureLabel: passed ? 1 : classificationMask ? 0 : null,
                timeRegressionMask: passed, successfulEffectiveMotionTime_s: passed ? time : null,
                captureTime_s: passed ? time : null}};
        }
    }
    await Promise.all(Array.from({length:Math.min(4, outcomes.length)}, work));
    signal.throwIfAborted();
    const best = bestMeasuredCandidate(outcomes), comparisonId = randomUUID();
    const result = {searchId:round.searchId, comparisonId, modelId:round.modelId,
        environmentHash:round.environmentHash, completionVersion:round.completionVersion,
        physicsEngine:'Bullet', physicsProfile:bullet.PHYSICS_PROFILE.id, physicsRevision:bullet.revision,
        rows:outcomes, bestCandidateId:best?.candidateId ?? null,
        bestSuccessfulTime_s:best?.label.successfulEffectiveMotionTime_s ?? null,
        successfulCandidates:outcomes.filter(row=>row.label.status==='success').length,
        physicsRuns:outcomes.length, candidatePoolOnly:true, singleProfileOnly:true, trainingEligible:false};
    const directory = resolve(root,'output/platform-web/bullet/comparisons',round.searchId,comparisonId);
    mkdirSync(directory,{recursive:true});
    writeFileSync(resolve(directory,'comparison.json'),JSON.stringify(result,null,2),{flag:'wx'});
    return result;
}
