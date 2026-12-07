import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {gzipSync, gunzipSync} from 'node:zlib';
import {buildHandPlans, inspectPlan} from '../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from '../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {nativeKit, finishWebCandidate, candidateStock} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {createSupportedGroovePolicy} from '../algorithms/track_gnn/scripts/lib/rendered-supported-groove-policy-v1.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {simulatePose3dCandidate} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-live-physics-v1.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-two-layer-reference/curved');
mkdirSync(resolve(directory, 'records'), {recursive: true});
const input = JSON.parse(readFileSync('tests/fixtures/gnn-upper-lower-prefix.json')).input;
const catalog = renderedCatalog(), kit = nativeKit(input), policy = createSupportedGroovePolicy();
const physicsSHA256 = sha(readFileSync('packages/marble-physics/simulate.mjs'));
const write = (file, value) => writeFileSync(resolve(directory, file), JSON.stringify(value, null, 2) + '\n');
const entries = [];
for (const plan of buildHandPlans().filter(plan => plan.family === 'turned-down-12-and-up-receiver')) {
    const inspected = inspectPlan(plan, input.inventory);
    if (!inspected.staticQualified) continue;
    const visits = plan.visits.slice(0, -1).map(visit => {
        const body = plan.entities.find(entity => entity.id === visit.id);
        const registered = catalog.proof.models.find(proof => proof.modelId === 'rendered/' + body.model).channels;
        const passage = registered.find(passage => passage.inputPortId === visit.input && passage.outputPortId === visit.output
            || passage.inputPortId === visit.output && passage.outputPortId === visit.input);
        assert(passage);
        return {...visit, witness: passage.inputPortId === visit.input ? passage.path.points : [...passage.path.points].reverse(),
            kind: passage.path.kind, provenance: 'registered', closedVertical: false};
    });
    const candidate = finishWebCandidate({entities: plan.entities.filter(entity => entity.id !== 'finish'), visits}, kit,
        {cols: input.cols, rows: input.rows, maxLayers: 2}, policy);
    if (!candidate) continue;
    const candidateId = 'curved-reference-' + plan.id;
    candidate.scheme = {...candidate.scheme, scheme_id: candidateId, name: '二层弯道接收 · 待物理复核'};
    entries.push({candidateId, static: {geometryFamily: 'rendered-pose3d', plan: candidate.plan, scheme: candidate.scheme},
        prediction: candidateStock(candidate), reuse: passageUsage(candidate.plan),
        refinement: {family: plan.family, fromEmptyGNN: false, selectedFrom: 'original registered curved-receiver family'}});
}
const protocol = {kind: 'registered-curved-receiver-reference', kit: 4, input, candidates: entries.length,
    physicsSHA256, scriptSHA256: sha(readFileSync(new URL(import.meta.url))),
    sourceSHA256: sha(readFileSync('algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs')),
    frequencies: [1920, 3840, 7680], maximumRelativeTimeSpread: .05, fromEmptyGNN: false,
    changedPhysicsParameters: [], exhaustive: false};
write('protocol.json', protocol); write('candidates.json', entries);
console.log(JSON.stringify({phase: 'generated', candidates: entries.length}));
const rows = [];
for (const entry of entries) {
    const file = resolve(directory, 'records', entry.candidateId + '.json.gz');
    let value;
    if (existsSync(file)) {
        value = JSON.parse(gunzipSync(readFileSync(file)));
        assert.equal(value.physicsSHA256, physicsSHA256);
        assert.equal(stable(value.entry.static), stable(entry.static));
    } else {
        value = {entry, physicsSHA256, ...await simulatePose3dCandidate(entry)};
        const measurements = [{frequency: 3840, label: value.label}];
        if (value.label.status === 'success') for (const frequency of [1920, 7680]) {
            const checked = await checkExtensionAtFrequency(entry, frequency);
            const stepFile = resolve(directory, 'records', entry.candidateId + '-' + frequency + '.json.gz');
            writeFileSync(stepFile, gzipSync(JSON.stringify(checked)));
            measurements.push({frequency, label: checked.label, file: stepFile});
            if (checked.label.status !== 'success') break;
        }
        const allPassed = measurements.length === 3 && measurements.every(value => value.label.status === 'success');
        const times = measurements.map(value => value.label.successfulEffectiveMotionTime_s);
        const spread = allPassed ? (Math.max(...times) - Math.min(...times))
            / (times.reduce((sum, value) => sum + value, 0) / times.length) : null;
        value.stability = {passed: allPassed && spread <= .05, spread, measurements};
        writeFileSync(file, gzipSync(JSON.stringify(value)));
    }
    rows.push({candidateId: entry.candidateId, stock: entry.prediction, reuse: entry.reuse,
        label: value.label, stability: value.stability, recordFile: file});
    write('report.json', {completed: false, protocol, rows});
    console.log(JSON.stringify(rows.at(-1)));
}
assert.equal(sha(readFileSync('packages/marble-physics/simulate.mjs')), physicsSHA256);
write('report.json', {completed: true, protocol, rows});
