import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {replayTailContacts} from './lib/gnn-contact-replay.mjs';
import {worldPort, pointWorld, modelQuery, transpose, applyR} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {pointOnArc} from '../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {gate} from '../algorithms/track_gnn/scripts/lib/rendered-multilayer-batch-physics-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-tail-diagnosis/v1');
mkdirSync(resolve(directory, 'replays'), {recursive: true});
const read = file => JSON.parse(readFileSync(file));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const save = (name, value) => writeFileSync(resolve(directory, name), JSON.stringify(value, null, 2) + '\n');
const reportFile = 'output/gnn-reuse-growth/v1/report.json';
const previous = read(reportFile);
assert(previous.completed);
const rows = previous.rows.filter(row => row.ancestry?.coverage === 'lower-layer-tail');
assert.equal(rows.length, 24);
const protectedFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs', 'algorithms/track_gnn/runtime-manifest.json'];
const pins = Object.fromEntries(protectedFiles.map(file => [file, sha(readFileSync(file))]));
const protocol = {kind: 'twenty-four-lower-layer-tail-diagnostic', sourceReport: reportFile,
    sourceReportSHA256: sha(readFileSync(reportFile)), protectedHashes: pins,
    sourcePins: Object.fromEntries(['scripts/diagnose_gnn_tail_extensions.mjs', 'scripts/lib/gnn-contact-replay.mjs']
        .map(file => [file, sha(readFileSync(file))])),
    ball: {radius_m: .008, initial_speed_mps: .85, friction: 1, restitution: .05},
    gravity_mps2: [0, 0, -9.81], trainingEligible: false, changesAppliedToDeployment: false};
save('protocol.json', protocol);
const energy = frame => .5 * Math.hypot(...frame.v) ** 2 + .2 * .008 ** 2 * Math.hypot(...frame.w) ** 2 + 9.81 * frame.p[2];
const compact = frame => ({time_s: frame.t, position_mm: frame.p.map(value => value * 1000),
    velocity_mps: frame.v, speed_mps: Math.hypot(...frame.v), energyPerMass_Jpkg: energy(frame)});
const atTime = (record, frequency, time) => record.solverTrace[Math.min(record.solverTrace.length - 1, Math.round(time * frequency))];
const axial = (frame, port) => frame.p.reduce((sum, value, axis) => sum
    + (value * 1000 - port.position_mm[axis]) * port.normal[axis], 0);

function floorDistance(body, world) {
    const inverse = transpose(body.r), origin = applyR(inverse, world.map((value, axis) => value - body.center_mm[axis]));
    const direction = applyR(inverse, [0, 0, -1]);
    return modelQuery(body.model).query.hits(origin, direction).find(value => value > .00001) ?? null;
}

function summarize(record, frequency) {
    const {plan, observation, simulation} = record, tailVisit = plan.visits.at(-2);
    const tail = plan.entities.find(body => body.id === tailVisit.id), visit = observation.visits.find(visit => visit.id === tail.id);
    assert(visit?.entry, 'Every selected candidate must have reached the new tail');
    const outlet = worldPort(tail, tailVisit.output), inlet = worldPort(tail, tailVisit.input);
    const afterEntry = record.solverTrace.filter(frame => frame.t >= visit.entry.time_s);
    const insideXY = afterEntry.filter(frame => Math.abs(frame.p[0] * 1000 - tail.center_mm[0]) <= 24
        && Math.abs(frame.p[1] * 1000 - tail.center_mm[1]) <= 24);
    const lowest = insideXY.reduce((best, frame) => frame.p[2] < best.p[2] ? frame : best, afterEntry[0]);
    const unexpectedExits = [];
    for (const port of modelQuery(tail.model).model.ports) {
        if (port.id === tailVisit.input || port.id === tailVisit.output) continue;
        const crossed = gate(plan, record.solverTrace, tail.id, port.id, false, visit.entry.time_s);
        if (crossed) unexpectedExits.push({port: port.id, world: worldPort(tail, port.id), crossing: crossed});
    }
    const entryFrame = atTime(record, frequency, visit.entry.time_s);
    const finish = plan.entities.find(body => body.id === 'finish');
    const floorAtOutlet_mm = floorDistance(tail, outlet.position_mm);
    const mkInside = outlet.position_mm.map((value, axis) => value + outlet.normal[axis] * .05);
    const mkFloorDistance_mm = floorDistance(finish, mkInside);
    return {frequency, status: observation.status, reason: observation.reason,
        enteredTail_s: visit.entry.time_s, passedTail: visit.passed, tailExit_s: visit.exit?.time_s ?? null,
        orderedPrefixPassed: observation.visits.filter(visit => visit.id !== tail.id).every(visit => visit.passed),
        missing: observation.missing, captureTime_s: observation.captureTime_s,
        termination: simulation.termination, atEntry: compact(entryFrame),
        forwardSpeedAtEntry_mps: entryFrame.v.reduce((sum, value, axis) => sum - value * inlet.normal[axis], 0),
        final: compact(record.solverTrace.at(-1)), finalAxialToExit_mm: axial(record.solverTrace.at(-1), outlet),
        lowestInsideTailXY: compact(lowest), maximumDropBelowInput_mm: inlet.position_mm[2] - lowest.p[2] * 1000,
        unexpectedExits, outlet, floorAtOutlet_mm, mkFloorDistance_mm,
        outletFloorHeightDifference_mm: floorAtOutlet_mm !== null && mkFloorDistance_mm !== null
            ? floorAtOutlet_mm - mkFloorDistance_mm : null};
}

const audited = [], references = new Map(), recordPins = {};
for (const row of rows) {
    const entry = read(row.result.entryFile), plan = entry.static.plan, tailVisit = plan.visits.at(-2);
    const tail = plan.entities.find(body => body.id === tailVisit.id);
    assert.deepEqual(entry.static.scheme.ball, protocol.ball);
    const category = tail.model === '12' ? '12-shared-junction'
        : tailVisit.kind === 'quarter-arc' ? 'curved-tail'
        : tailVisit.kind === 'center-elbow' ? 'open-cross-turn' : 'straight-tail';
    const floorRays = [.1, .25, .5, .75, .9].map(fraction => {
        const point_mm = pointWorld(tail, pointOnArc(tailVisit.witness, fraction));
        const distance_mm = floorDistance(tail, point_mm);
        return {fraction, point_mm, distance_mm};
    });
    const measurements = row.result.measurements.map(measurement => {
        assert.equal(sha(readFileSync(measurement.file)), measurement.sha256);
        const value = packed(measurement.file);
        assert.equal(value.originalSHA256, pins[protectedFiles[0]]);
        assert.equal(sha(stable({geometryFamily: entry.static.geometryFamily, plan: value.record.plan,
            scheme: value.record.scheme})), row.result.staticSHA256);
        recordPins[measurement.file] = measurement.sha256;
        references.set(entry.candidateId + ':' + measurement.frequency, {entry, record: value.record, file: measurement.file});
        return summarize(value.record, measurement.frequency);
    });
    audited.push({candidateId: row.candidateId, parentCandidateId: row.ancestry.parentCandidateId,
        category, parts: row.usage.physicalBodies, model: tail.model, kind: tailVisit.kind,
        tailId: tail.id, tailCenter_mm: tail.center_mm, floorRays, measurements});
}
const groups = {};
for (const row of audited) {
    const group = groups[row.category] ?? {candidates: 0, defaultPassed: 0, defaultRested: 0, defaultGrounded: 0, lowerStepFailures: 0};
    group.candidates++;
    const value = row.measurements[0];
    group.defaultPassed += value.status === 'success';
    group.defaultRested += value.termination.cause === 'rested' && value.status !== 'success';
    group.defaultGrounded += value.termination.cause === 'grounded' && value.status !== 'success';
    group.lowerStepFailures += row.measurements.some(value => value.frequency === 1920 && value.status === 'failure');
    groups[row.category] = group;
}
assert.equal(audited.filter(row => row.measurements[0].status === 'success').length, 4);
assert(audited.every(row => row.measurements.every(value => value.orderedPrefixPassed)));
save('audit.json', {groups, cases: audited, recordPins});

const rootId = read('output/gnn-reuse-growth/v1/reference.json').candidateId;
const chosen = [
    {name: 'straight-2', row: audited.find(row => row.parentCandidateId === rootId && row.model === '2'), frequency: 3840},
    {name: 'curve-6', row: audited.find(row => row.parentCandidateId === rootId && row.model === '6'), frequency: 1920},
    {name: 'curve-8', row: audited.find(row => row.parentCandidateId === rootId && row.model === '8'), frequency: 1920},
    {name: 'junction-12', row: audited.find(row => row.parentCandidateId === rootId && row.model === '12'
        && row.kind === 'center-elbow' && row.measurements[0].termination.cause === 'rested'), frequency: 3840},
    {name: 'cross-4', row: audited.find(row => row.category === 'open-cross-turn'), frequency: 3840},
    {name: 'curve-5', row: audited.find(row => row.model === '5' && row.category === 'curved-tail'), frequency: 1920},
    {name: 'curve-7', row: audited.find(row => row.model === '7' && row.category === 'curved-tail'), frequency: 1920}
];
assert(chosen.every(value => value.row));
const replays = [];
async function replay(name, selected, control = null) {
    const source = references.get(selected.row.candidateId + ':' + selected.frequency);
    const file = resolve(directory, 'replays', name + '.json.gz');
    let value;
    if (existsSync(file)) {
        value = packed(file); assert.equal(value.sourceSHA256, sha(readFileSync(source.file)));
        assert.deepEqual(value.requestedControl, control);
    } else {
        value = {...await replayTailContacts(source.entry, selected.frequency, source.record, {control}),
            sourceFile: source.file, sourceSHA256: sha(readFileSync(source.file)), requestedControl: control};
        writeFileSync(file, gzipSync(JSON.stringify(value)));
    }
    const summary = summarize(value.record, selected.frequency);
    const tailNormal = summary.outlet.normal;
    const opposingMK = value.record.contact.flatMap(frame => frame.manifolds
        .filter(contact => contact.id === 'finish' && contact.normalImpulse_Ns > .000001)
        .map(contact => ({time_s: frame.t, position_mm: frame.p.map(value => value * 1000),
            velocity_mps: frame.v, opposingFraction: -contact.normalFromSurface.reduce((sum, value, axis) => sum + value * tailNormal[axis], 0),
            ...contact})))
        .filter(contact => contact.opposingFraction > .01)
        .sort((a, b) => b.normalImpulse_Ns * b.opposingFraction - a.normalImpulse_Ns * a.opposingFraction);
    const row = {name, candidateId: selected.row.candidateId, frequency: selected.frequency,
        file, sha256: sha(readFileSync(file)), control, applied: value.applied, parity: value.parity,
        summary, strongestOpposingMK: opposingMK[0] ?? null,
        activeTailNormals: value.record.contact.flatMap(frame => frame.manifolds.filter(contact => contact.id === selected.row.tailId
            && contact.normalImpulse_Ns > .000001).map(contact => ({time_s: frame.t, normal: contact.normalFromSurface,
                impulse_Ns: contact.normalImpulse_Ns, friction: contact.solverContacts[0]?.friction}))).slice(0, 20)};
    replays.push(row); save('replays.json', replays);
    console.log(JSON.stringify({name, frequency: selected.frequency, tailPassed: summary.passedTail,
        termination: summary.termination.cause, finalAxial_mm: summary.finalAxialToExit_mm,
        prefixMatched: value.parity.passed ?? value.parity.prefixMatchedThrough_s}));
    return value;
}

for (const selected of chosen) await replay(selected.name, selected);
for (const selected of chosen.slice(0, 3)) {
    const source = references.get(selected.row.candidateId + ':' + selected.frequency);
    const visit = source.record.observation.visits.find(visit => visit.id === selected.row.tailId);
    await replay(selected.name + '-without-MK', selected, {kind: 'remove-downstream-MK-collider', time_s: visit.entry.time_s});
}
const curved = chosen.find(value => value.name === 'curve-8');
const curvedSource = references.get(curved.row.candidateId + ':' + curved.frequency);
const curvedVisit = curvedSource.record.observation.visits.find(visit => visit.id === curved.row.tailId);
const soleContact = curvedSource.record.trace.find(frame => frame.t > curvedVisit.entry.time_s + .2
    && frame.contacts.length === 1 && frame.contacts[0] === curved.row.tailId);
assert(soleContact);
await replay('curve-8-zero-tail-friction', curved, {kind: 'zero-tail-pair-friction', time_s: soleContact.t});
for (const selected of chosen.filter(value => ['straight-2', 'curve-8'].includes(value.name))) {
    const source = references.get(selected.row.candidateId + ':' + selected.frequency);
    await replay(selected.name + '-longer-rest-observation', selected, {kind: 'extend-rest-observation',
        rest_s: 5, time_s: source.record.simulation.termination.t});
}
for (const selected of chosen.filter(value => ['straight-2', 'curve-5', 'curve-6', 'curve-7', 'curve-8'].includes(value.name))) {
    const baseline = packed(replays.find(row => row.name === selected.name).file);
    const outlet = worldPort(baseline.record.plan.entities.find(body => body.id === selected.row.tailId),
        baseline.record.plan.visits.at(-2).output);
    const firstMK = baseline.record.contact.find(frame => frame.manifolds.some(contact => contact.id === 'finish'
        && contact.normalImpulse_Ns > .0000001 && contact.normalFromSurface.reduce((sum, value, axis) =>
            sum + value * outlet.normal[axis], 0) < -.01));
    const time_s = firstMK ? firstMK.t - 1 / selected.frequency : baseline.record.contact
        .find(frame => Math.hypot(...frame.p.map((value, axis) => value - baseline.record.solverTrace.at(-1).p[axis])) < .001).t;
    await replay(selected.name + '-late-MK-disabled', selected,
        {kind: 'disable-downstream-MK-collision', time_s});
    if (selected.name === 'straight-2') await replay(selected.name + '-late-MK-removed', selected,
        {kind: 'remove-downstream-MK-collider', time_s});
}

for (const file of protectedFiles) assert.equal(sha(readFileSync(file)), pins[file]);
save('report.json', {completed: true, protocol, cases: audited, groups, replays,
    baselineReplaysExact: replays.filter(row => !row.control).every(row => row.parity.passed),
    controls: 'Removal and local zero-friction interventions are diagnostic counterfactuals, excluded from usable routes and training samples.',
    scope: 'These 24 bounded candidates share the earlier reuse core. Results do not establish all long-track failure causes.',
    recordPins});
console.log(JSON.stringify({completed: true, groups, controls: replays.filter(row => row.control).map(row => ({name: row.name,
    passedTail: row.summary.passedTail, finalAxial_mm: row.summary.finalAxialToExit_mm}))}));
