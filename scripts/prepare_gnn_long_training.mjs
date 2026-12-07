import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync, copyFileSync, renameSync} from 'node:fs';
import {resolve, relative} from 'node:path';
import {gunzipSync, gzipSync} from 'node:zlib';
import {trainingStructureKey} from './lib/gnn-training-structure.mjs';
import {fitsInventory} from './lib/gnn-kit-route-transfer.mjs';
import {checkExtensionAtFrequency} from './lib/gnn-extension-step-check.mjs';
import {staticRoute, curriculum, MODELS} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {goodQuality} from '../algorithms/track_gnn/scripts/lib/rendered-numerical-unification-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const root = resolve('output/gnn-long-training/v1');
const directory = resolve(root, 'data');
const limit = Number(process.argv.find(value => value.startsWith('--limit='))?.slice(8) ?? 192);
const partition = process.argv.find(value => value.startsWith('--precompute-part='))?.slice(18);
const [part, parts] = partition ? partition.split('/').map(Number) : [0, 1];
assert(Number.isInteger(part) && Number.isInteger(parts) && parts > part && part >= 0 && parts <= 8);
assert(Number.isInteger(limit) && limit > 0 && limit <= 400);
for (const folder of [directory, resolve(root, 'qualification'), resolve(directory, 'legacy')]) mkdirSync(folder, {recursive: true});
const legacyRoot = resolve('D:/Desktop/虚拟搭建/BlocksBuilding-MotionDesign(1)/BlocksBuilding-MotionDesign/output/rendered-bore-observer-audit/v2/56768c26-e51e-4ec7-ba83-95ad1eb41493');
const legacyFiles = ['contexts.json', 'routes.inputs.jsonl', 'routes.labels.jsonl', 'decisions.inputs.jsonl', 'decisions.labels.jsonl', 'pairs.labels.jsonl'];
const legacyPins = {};
const oldProtocol = read('algorithms/track_gnn/ml/experiments/rendered-pose3d/v1/b07611ed-9edc-4c3c-bbc0-f28a954c3048/protocol.json');
for (const file of legacyFiles) {
    const source = resolve(legacyRoot, file), destination = resolve(directory, 'legacy', file);
    const pinned = Object.entries(oldProtocol.datasetPins).find(([path]) => path.endsWith('/56768c26-e51e-4ec7-ba83-95ad1eb41493/' + file));
    assert(pinned, 'Missing original dataset pin for ' + file);
    legacyPins[file] = pinned[1];
    if (!existsSync(destination)) {
        assert.equal(sha(readFileSync(source)), pinned[1]);
        copyFileSync(source, destination);
    }
    assert.equal(sha(readFileSync(destination)), legacyPins[file]);
}
if (!partition) writeFileSync(resolve(directory, 'legacy-source-pins.json'), JSON.stringify({sourceDirectory: legacyRoot, files: legacyPins}, null, 2) + '\n');
const cases = read('output/gnn-cache/v1/api-cases.json');
const physicsSHA256 = sha(readFileSync('algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs'));
const sources = [resolve('output/gnn-kit-refinement/v1/physical-cache'), resolve(root, 'records')];
for (let number = 1; number <= 12; number++) sources.push(resolve('output/gnn-kit-refinement/v1/kit-' + String(number).padStart(2, '0') + '-local/records'));
const seenFiles = new Set(), shapes = new Map(), parents = new Map();
const shapesFile = resolve(directory, 'candidate-ledger.jsonl');
if (!partition) writeFileSync(shapesFile, '');
for (const folder of sources) {
    if (!existsSync(folder)) continue;
    for (const name of readdirSync(folder).filter(name => name.endsWith('.json.gz')).sort()) {
        const file = resolve(folder, name), value = packed(file);
        assert.equal(value.physicsSHA256, physicsSHA256);
        assert.equal(value.productionParity?.passed, true);
        const entry = value.entry;
        const physical = sha(stable(entry.static));
        if (seenFiles.has(physical)) continue;
        seenFiles.add(physical);
        const structureKey = trainingStructureKey(entry.static.plan);
        const row = {file: relative(process.cwd(), file).replaceAll('\\', '/'), candidateId: entry.candidateId,
            structureKey, physical, total: entry.static.plan.entities.length,
            layers: new Set(entry.static.plan.visits.map(visit => entry.static.plan.entities.find(entity => entity.id === visit.id).center_mm[2])).size,
            status: value.label.status, time_s: value.label.successfulEffectiveMotionTime_s,
            parentCandidateId: entry.localExtension?.parentCandidateId ?? entry.localAdaptation?.parentCandidateId ?? null,
            compatibleKits: cases.filter(test => fitsInventory(entry, test.input)).map(test => test.number),
            stepKey: name.slice(0, -8), candidatePrefix: entry.candidateId.split('-').slice(0, 2).join('-')};
        parents.set(row.candidateId, row);
        if (!partition) writeFileSync(shapesFile, JSON.stringify(row) + '\n', {flag: 'a'});
        const old = shapes.get(structureKey);
        if (!old || row.physical < old.physical) shapes.set(structureKey, row);
    }
}
function ancestor(row) {
    const visited = new Set();
    while (row.parentCandidateId && parents.has(row.parentCandidateId)) {
        assert(!visited.has(row.candidateId)); visited.add(row.candidateId); row = parents.get(row.parentCandidateId);
    }
    return row.structureKey;
}
// Round-robin across size, layer and observed outcome, determined before fitting.
const buckets = new Map();
for (const row of shapes.values()) {
    const bucket = [Math.min(row.total, 12), row.layers, row.status].join(':');
    if (!buckets.has(bucket)) buckets.set(bucket, []);
    buckets.get(bucket).push(row);
}
const ordered = [...buckets.values()].sort((a, b) => b[0].total - a[0].total || b[0].layers - a[0].layers || a[0].status.localeCompare(b[0].status));
for (const bucket of ordered) bucket.sort((a, b) => sha('20261118:' + a.structureKey).localeCompare(sha('20261118:' + b.structureKey)));
const chosen = [];
for (let rank = 0; chosen.length < limit && ordered.some(bucket => bucket[rank]); rank++)
    for (const bucket of ordered) if (bucket[rank] && chosen.length < limit) chosen.push(bucket[rank]);
installExactQueryCache();
const samples = [], qualification = [], skipped = [];
for (const row of chosen.filter((_, index) => index % parts === part)) {
    const original = packed(resolve(row.file)), entry = original.entry;
    const checks = [{frequency: 3840, label: original.label, quality: original.quality, stepSHA256: original.record.stepSHA256,
        recordFile: row.file, recordSHA256: sha(readFileSync(resolve(row.file)))}];
    for (const frequency of [1920, 7680]) {
        const file = resolve(root, 'qualification', row.physical + '-' + frequency + '.json.gz');
        let value;
        if (existsSync(file)) value = packed(file);
        else {
            const previous = resolve('output/gnn-kit-refinement/v1/step-cache', row.stepKey + '-' + frequency + '.json.gz');
            if (existsSync(previous)) {
                const candidate = packed(previous);
                assert.equal(stable(candidate.record.plan), stable(entry.static.plan));
                assert.equal(stable(candidate.record.scheme), stable(entry.static.scheme));
                value = candidate;
            } else value = await checkExtensionAtFrequency(entry, frequency);
            const temporary = file + '.' + process.pid + '.tmp';
            writeFileSync(temporary, gzipSync(JSON.stringify(value))); renameSync(temporary, file);
        }
        assert.equal(value.originalSHA256, physicsSHA256);
        checks.push({frequency, label: value.label, quality: value.quality, stepSHA256: value.record.stepSHA256,
            recordFile: relative(process.cwd(), file).replaceAll('\\', '/'), recordSHA256: sha(readFileSync(file))});
    }
    const good = checks.every(check => goodQuality(check.quality));
    const passed = good && checks.every(check => check.label.status === 'success');
    const failed = good && checks.every(check => check.label.status === 'failure');
    const times = checks.map(check => check.label.successfulEffectiveMotionTime_s);
    const spread = passed ? (Math.max(...times) - Math.min(...times)) / (times.reduce((a, b) => a + b, 0) / 3) : null;
    const accepted = failed || passed && spread <= .05;
    const result = {...row, accepted, target: passed && accepted ? 1 : failed ? 0 : null,
        spread, checks, qualification: 'three-frequency-native-order-development-v1', sixSettingQualified: false};
    qualification.push(result);
    if (accepted && !partition) {
        const compatible = row.compatibleKits;
        const offset = parseInt(row.structureKey.slice(0, 8), 16) % compatible.length;
        const kitNumbers = Array.from({length: Math.min(3, compatible.length)}, (_, index) => compatible[(offset + index) % compatible.length]);
        for (const kitNumber of kitNumbers) {
            const stock = cases[kitNumber - 1].input.inventory;
            const inventory = Object.fromEntries(MODELS.map(model => [model, stock[model + '.glb'] ?? 0]));
            try {
                const input = staticRoute({plan: entry.static.plan}, inventory), demo = curriculum(input);
                samples.push({id: row.structureKey + ':' + kitNumber, physical: row.structureKey,
                    family: ancestor(row), origin: row.file, layers: row.layers, total: row.total, kitNumber,
                    target: result.target, time_s: result.target === 1 ? original.label.successfulEffectiveMotionTime_s : null,
                    qualification: result.qualification, input, decisions: demo.steps});
            } catch (error) {skipped.push({candidateId: row.candidateId, kitNumber, reason: error.message});}
        }
    }
    if (!partition) {
        writeFileSync(resolve(directory, 'qualification.json'), JSON.stringify({physicsSHA256, frequencies: [1920, 3840, 7680],
        relativeSpreadLimit: .05, rawRecordedInputs: seenFiles.size, uniqueStructures: shapes.size,
        selected: chosen.length, rows: qualification, skipped}, null, 2) + '\n');
        writeFileSync(resolve(directory, 'qualified-contexts.jsonl'), samples.map(sample => JSON.stringify(sample)).join('\n') + '\n');
    }
    console.log(JSON.stringify({candidate: row.candidateId, total: row.total, layers: row.layers,
        accepted, target: result.target, spread, qualifiedContexts: samples.length}));
}
console.log(JSON.stringify({finished: true, structures: shapes.size, qualifiedStructures: new Set(samples.map(sample => sample.physical)).size,
    qualifiedContexts: samples.length, skipped: skipped.length}));
