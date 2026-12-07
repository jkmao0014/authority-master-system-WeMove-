import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {mkdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync} from 'node:zlib';
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import * as engine from '../assets/vendor/wemove-numerics/v1/marble-sim.mjs';
import {loadWebRound} from './lib/platform-web-v3.mjs';
import {bestMeasuredCandidate} from './lib/physical-candidate-choice-v1.mjs';
import {MODEL_ID, COMPLETION_VERSION, CANDIDATE_LIMIT, twoLayerEnvironment} from './lib/platform-two-layer-v2.mjs';
import {measureNaturalDrop} from './lib/two-layer-natural-drop-physics.mjs';
import {simulatePose3dCandidate} from './lib/rendered-pose3d-live-physics-v1.mjs';
import {measureReuseDrop} from './lib/rendered-reuse-drop-observer-v1.mjs';
import {REUSE_SEARCH_METHOD} from './lib/rendered-three-layer-reuse-search-v1.mjs';
import {THREE_ARM, THREE_MODEL_ID, THREE_CANDIDATE_LIMIT, LEGACY_THREE_COMPLETION_VERSION, isCombinedModel, combinedEnvironment}
    from './lib/platform-combined-layers-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
import {JOINT_MODEL,JOINT_MAXIMUM_CANDIDATES,jointEnvironment} from './lib/platform-joint-four-v1.mjs';

async function measureEntry(entry, {joint, combined, three}) {
    const {totalEntities, functionalEntities, supportEntities, actualLayers: layers} = entry.prediction;
    let observation, label;
    try {
        if (three && layers === 3 && entry.prediction.searchMethod === REUSE_SEARCH_METHOD) {
            ({observation,label} = await measureReuseDrop(entry));
        } else if (combined && (layers === 1 || (three && layers === 3 && !entry.static.flights))) {
            assert.equal(entry.prediction.routeLayers, layers);
            // The gate observer checks each passage, including revisits of the same physical block.
            const result = await simulatePose3dCandidate(entry, {checkQuality: false});
            observation = result.record.observation;
            label = result.label;
            if (label.status === 'success') {
                const finishTime = result.record.simulation.goal_reached_at_s;
                assert(Number.isFinite(finishTime));
                label = {...label, captureTime_s: finishTime, successfulEffectiveMotionTime_s: finishTime};
            }
        } else {
            assert(layers === 2 || (three && layers === 3 && entry.static.flights?.length === 2)
                || (joint && layers === 4 && entry.static.flights?.length === 3));
            observation = await measureNaturalDrop(entry.static, engine);
            const passed = observation.passed;
            const censored = !passed && observation.termination === 'safety_limit';
            label = {
                status: passed ? 'success' : censored ? 'censored' : 'failure',
                reason: passed ? ({3:'two-ordered-natural-drops-to-MK',4:'three-ordered-natural-drops-to-MK'}[layers]
                    ?? 'ordered-natural-drop-to-MK') :
                    observation.reached ? 'planned-route-incomplete' : observation.termination,
                classificationMask: !censored, captureLabel: passed ? 1 : censored ? null : 0,
                timeRegressionMask: passed, successfulEffectiveMotionTime_s: passed ? observation.time_s : null,
                captureTime_s: passed ? observation.time_s : null,
            };
        }
    } catch (error) {
        label = {status: 'execution-error', reason: error.message, classificationMask: false, captureLabel: null,
            timeRegressionMask: false, successfulEffectiveMotionTime_s: null, captureTime_s: null};
    }
    const row = {candidateId: entry.candidateId, totalEntities, functionalEntities, supportEntities, layers, label};
    return {row, observation};
}

function executionError(entry, reason) {
    const {totalEntities, functionalEntities, supportEntities, actualLayers: layers} = entry.prediction;
    const row = {candidateId: entry.candidateId, totalEntities, functionalEntities, supportEntities, layers,
        label: {status: 'execution-error', reason, classificationMask: false, captureLabel: null,
            timeRegressionMask: false, successfulEffectiveMotionTime_s: null, captureTime_s: null}};
    return {row};
}

async function compareJointEntries(entries, flags) {
    // Isolate Rapier runs so a single expensive contact case cannot prevent the comparison from finishing.
    const timeoutMs = 30000;
    const outcomes = new Array(entries.length);
    let nextIndex = 0;
    async function work() {
        while (nextIndex < entries.length) {
            const index = nextIndex++;
            const entry = entries[index];
            try {
                const worker = new Worker(new URL(import.meta.url), {workerData: {entry, flags}});
                let timer;
                try {
                    outcomes[index] = await new Promise((resolve, reject) => {
                        timer = setTimeout(() => reject(Error('仿真超时（' + timeoutMs / 1000 + ' 秒）')), timeoutMs);
                        worker.once('message', resolve);
                        worker.once('error', reject);
                        worker.once('exit', code => reject(Error('仿真进程退出（' + code + '）')));
                    });
                } finally {
                    clearTimeout(timer);
                    worker.unref();
                    void worker.terminate().catch(() => {});
                }
            } catch (error) {
                outcomes[index] = executionError(entry, error.message);
            }
        }
    }
    await Promise.all(Array.from({length: Math.min(4, entries.length)}, work));
    return outcomes;
}

async function main() {
    let text = '';
    for await (const chunk of process.stdin) text += chunk;
    const {searchId} = JSON.parse(text);
    const round = loadWebRound(searchId);
    const joint = round.modelId === JOINT_MODEL;
    const combined = joint || isCombinedModel(round.modelId);
    const three = joint || round.modelId === THREE_MODEL_ID;
    assert(combined || round.modelId === MODEL_ID);
    const legacyThree = !joint && three && round.completionVersion === LEGACY_THREE_COMPLETION_VERSION;
    const profile = joint ? jointEnvironment()
        : combined ? combinedEnvironment(three ? THREE_ARM : undefined, {legacyThree}) : twoLayerEnvironment();
    assert.equal(round.completionVersion, combined ? profile.environment.version : COMPLETION_VERSION);
    assert.equal(round.environmentHash, profile.environmentHash);
    assert.equal(engine.PHYSICS_PROFILE.time_step_s, 1 / 3840);
    assert(round.entries.length <= (joint ? JOINT_MAXIMUM_CANDIDATES
        : CANDIDATE_LIMIT + (combined ? 6 : 0) + (three ? THREE_CANDIDATE_LIMIT : 0)));
    const comparisonId = randomUUID();
    const directory = resolve(root, 'output/platform-web', joint ? 'v21' : three ? (legacyThree ? 'v19' : 'v20') : combined ? 'v18' : 'v17',
        'comparisons', searchId, comparisonId);
    mkdirSync(directory, {recursive: true});
    const rows = [];
    function persist({row, observation}) {
        rows.push(row);
        writeFileSync(resolve(directory, row.candidateId + '.json.gz'), gzipSync(JSON.stringify({row, observation})));
    }
    const flags = {joint, combined, three};
    if (joint) {
        for (const outcome of await compareJointEntries(round.entries, flags)) persist(outcome);
    } else {
        for (const entry of round.entries) persist(await measureEntry(entry, flags));
    }
    const best = bestMeasuredCandidate(rows);
    const comparison = {
        searchId, comparisonId, modelId: round.modelId, environmentHash: round.environmentHash,
        completionVersion: round.completionVersion,
        rows, bestCandidateId: best?.candidateId ?? null,
        bestSuccessfulTime_s: best?.label.successfulEffectiveMotionTime_s ?? null,
        successfulCandidates: rows.filter(row => row.label.status === 'success').length,
        physicsRuns: rows.length, candidatePoolOnly: true, singleProfileOnly: true, trainingEligible: false,
    };
    writeFileSync(resolve(directory, 'comparison.json'), JSON.stringify(comparison, null, 2));
    process.stdout.write(JSON.stringify(comparison));
}

if (isMainThread) await main();
else parentPort.postMessage(await measureEntry(workerData.entry, workerData.flags));
