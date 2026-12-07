import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {gate} from './rendered-multilayer-batch-physics-v1.mjs';
import {renderedCatalog} from './rendered-catalog-v1.mjs';
import {nativeProbeMeshes} from './rendered-receiver-probe-v1.mjs';
import {planScheme} from './rendered-two-layer-plans-v1.mjs';
import {PROJECT_ROOT as root, sha, stable} from './platform-simulation.mjs';

export const HANDOFF_SCREEN_VERSION = 'native-landing-handoff-required-v1';

const horizons = Object.freeze({landing: 0.9, handoff: 1.2});
const stageLimit = 80;
const groupLimit = 8;
const statuses = ['pass', 'reject-order', 'reject-ground', 'reject-stop', 'unknown'];
import * as bullet from '../../../../packages/marble-physics/bullet.mjs';
let engines;

async function loadEngines() {
    if (process.env.WEMOVE_LIVE_BULLET==='1') return Object.fromEntries(
        Object.entries(horizons).map(([stage,horizon]) => [stage, {
            simulate: (scheme,meshes,endpoints,progress,observe) => bullet.simulate(scheme,meshes,endpoints,progress,observe,{horizon}),
        }]));
    const folder = resolve(root, 'assets/vendor/wemove-numerics/v1');
    const original = readFileSync(resolve(folder, 'marble-sim.mjs'));
    const manifest = JSON.parse(readFileSync(resolve(folder, 'manifest.json')));
    assert.equal(sha(original), manifest.files['marble-sim.mjs'], '平台仿真引擎校验失败');
    const rapierUrl = JSON.stringify(pathToFileURL(resolve(folder, 'rapier.mjs')).href);
    const source = original.toString('utf8');
    assert.equal(source.split("'./rapier.mjs'").length, 2);
    assert.equal(source.split('safety_budget_s:45').length, 2);
    const absoluteImports = source.replace("'./rapier.mjs'", rapierUrl);
    const load = async stage => {
        const adapted = absoluteImports.replace('safety_budget_s:45', 'safety_budget_s:' + horizons[stage]);
        return import('data:text/javascript;base64,' + Buffer.from(adapted).toString('base64'));
    };
    return {landing: await load('landing'), handoff: await load('handoff')};
}

function configuration(row) {
    return {
        entities: row.state.entities.map(entity => [entity.id, entity.model, entity.center_mm, entity.quaternion_xyzw]),
        visits: row.state.visits.map(visit => [visit.id, visit.input, visit.output]),
        flight: {from: row.flight.from, to: row.flight.to},
    };
}

function sameOrder(expected, actual) {
    return expected.length === actual.length && expected.every((id, index) => id === actual[index]);
}

async function probe(row, key, stage) {
    const {state, flight} = row;
    const {WTrack} = renderedCatalog();
    const scheme = planScheme({...state, id: 'prefix-probe-' + key.slice(0, 20), title: '接球短仿真'});
    const endpoints = {start: WTrack.endpoint(scheme, scheme.start), route: []};
    const contacts = new Map(), trace = [];
    engines ??= loadEngines();
    const engine = (await engines)[stage];
    const result = await engine.simulate(scheme, nativeProbeMeshes(scheme), endpoints, () => {}, frame => {
        for (const id of frame.contacts) if (!contacts.has(id)) contacts.set(id, frame.t);
        if (stage === 'handoff') trace.push(frame);
    });
    assert.equal(result.time_step_s, 1 / 3840);
    assert.deepEqual(result.gravity_mps2, [0, 0, -9.81]);
    const groundTime = result.first_ground_contact?.t ?? Infinity;
    const drop = result.transitions.find(event => event.kind === 'free_flight' &&
        event.from_instance === flight.from && event.to_instance === flight.to &&
        event.drop_m >= 0.024 && event.end_s < groundTime);
    const beforeCatch = [...contacts].filter(([, time]) => time <= (drop?.end_s ?? groundTime)).map(([id]) => id);
    const expected = state.visits.slice(0, row.upperCount + 1).map(visit => visit.id);
    const stopped = ['rested', 'left_workspace'].includes(result.termination.cause);
    if (!drop) return Number.isFinite(groundTime) ? 'reject-ground' : stopped ? 'reject-stop' : 'unknown';
    if (!sameOrder(expected, beforeCatch)) return 'reject-order';
    if (stage === 'landing') return 'pass';
    const [receiver, next] = state.visits.slice(-2);
    const exit = gate(state, trace, receiver.id, receiver.output, false, drop.end_s);
    const entry = exit && gate(state, trace, next.id, next.input, true, exit.time_s - 1 / 240);
    const nextContact = contacts.get(next.id);
    const beforeNext = [...contacts].filter(([, time]) => time <= (nextContact ?? groundTime)).map(([id]) => id);
    const arrived = Number.isFinite(nextContact) && nextContact >= drop.end_s && nextContact < groundTime;
    if (arrived && !sameOrder([...expected, next.id], beforeNext)) return 'reject-order';
    if (arrived && exit && entry && entry.time_s < groundTime) return 'pass';
    if (!arrived && Number.isFinite(groundTime)) return 'reject-ground';
    return !arrived && stopped ? 'reject-stop' : 'unknown';
}

export function createHandoffScreen() {
    const memo = new Map();
    const stats = Object.fromEntries(Object.keys(horizons).map(stage =>
        [stage, {runs: 0, hits: 0, deferred: 0, statuses: Object.fromEntries(statuses.map(status => [status, 0]))}]));
    async function screen(groups, width) {
        const kept = [];
        for (const group of groups) {
            const rows = [];
            const checks = {landing: 0, handoff: 0};
            for (const row of group) {
                if (rows.length === width) break;
                const lowerVisits = row.state.visits.length - row.upperCount;
                const stage = row.flight && (lowerVisits === 1 ? 'landing' : lowerVisits === 2 ? 'handoff' : null);
                if (stage) {
                    const key = sha(stable(configuration(row)));
                    const count = stats[stage];
                    let status = memo.get(key);
                    if (checks[stage] < groupLimit && count.runs + count.hits < stageLimit) {
                        checks[stage]++;
                        if (status) count.hits++;
                        else {
                            status = await probe(row, key, stage);
                            count.runs++;
                            count.statuses[status]++;
                            memo.set(key, status);
                        }
                    } else count.deferred++;
                    if (stage === 'handoff' && status !== 'pass') continue;
                    if (status?.startsWith('reject-')) continue;
                }
                rows.push(row);
            }
            kept.push(rows);
        }
        return kept;
    }
    const diagnostics = () => ({version: HANDOFF_SCREEN_VERSION, horizons, stageLimit, groupLimit, stages: structuredClone(stats)});
    return {screen, diagnostics};
}
