import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync, renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
import {gunzipSync} from 'node:zlib';
import {extendReuseReference, thirdLayerCaps} from './lib/gnn-reuse-extension.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {passageUsage} from '../algorithms/track_gnn/scripts/lib/rendered-multilevel-reuse-v1.mjs';
import {nativeKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const directory = resolve('output/gnn-reuse-growth/v1');
for (const folder of ['entries', 'records', 'results', 'examples']) mkdirSync(resolve(directory, folder), {recursive: true});
const read = file => JSON.parse(readFileSync(file));
const packed = file => JSON.parse(gunzipSync(readFileSync(file)));
const write = (file, value) => {
    const target = resolve(directory, file), temporary = target + '.tmp';
    writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n'); renameSync(temporary, target);
};
const input = {...read('tests/fixtures/gnn-upper-lower-prefix.json').input, maxLayers: 2};
const seedFile = 'output/gnn-two-layer-reference/material/records/grip-100-3840.json.gz';
const seed = packed(seedFile);
const root = {candidateId: 'reference-grip1-8758fa566ed3a0340d749c41',
    static: {geometryFamily: 'rendered-pose3d', plan: seed.record.plan, scheme: seed.record.scheme},
    reuse: passageUsage(seed.record.plan), ancestry: {familyId: 'two-layer-upper-lower-8758', depth: 0}};
const sourceFiles = ['scripts/grow_gnn_reuse_references.mjs', 'scripts/run_gnn_profile_physics.mjs',
    'scripts/lib/gnn-reuse-extension.mjs', 'scripts/lib/gnn-profile-physics.mjs'];
const protectedFiles = ['packages/marble-physics/simulate.mjs', 'apps/web/public/vendor/marble-sim.mjs',
    'algorithms/track_gnn/assets/vendor/wemove-numerics/v1/marble-sim.mjs',
    'algorithms/track_gnn/runtime-manifest.json'];
const protocol = {objective: 'stable-two-layer-reuse-extension', seedFile, seedSHA256: sha(readFileSync(seedFile)),
    input, ball: root.static.scheme.ball, frequencies: [1920, 3840, 7680], maximumRelativeTimeSpread: .05,
    sourcePins: Object.fromEntries(sourceFiles.map(file => [file, sha(readFileSync(file))])),
    protectedHashes: Object.fromEntries(protectedFiles.map(file => [file, sha(readFileSync(file))])),
    limits: {workers: 2, growthDefaultRuns: 96, childrenPerParent: 10, stableParentsPerWave: 3,
        maximumWaves: 6, stableTarget: 12, desiredMaximumBodies: 8, tailCoverageRuns: 24, thirdLayerDefaultRuns: 12},
    fromEmptyGNN: false, independentTest: false, trainingAdmission: false,
    qualification: 'Fixed friction1 development family. Descendants share ancestry for future family-grouped splits.'};
write('protocol.json', protocol); write('reference.json', root);
installExactQueryCache();
const rows = [], entries = new Map([[root.candidateId, root]]), seen = new Set([nativeKey(root.static.plan)]);
let generated = 0;
function saveProgress(completed = false) {
    const growth = rows.filter(row => row.phase === 'growth'), qualified = growth.filter(row => row.result.stable);
    write('report.json', {completed, protocol, tested: rows.length, growthTested: growth.length,
        newStableTwoLayer: qualified.length, maximumStableBodies: Math.max(5, ...qualified.map(row => row.usage.physicalBodies)),
        generated, rows});
}
function entryFile(entry) {
    const file = resolve(directory, 'entries', entry.candidateId + '.json');
    if (existsSync(file)) assert.equal(stable(read(file).static), stable(entry.static));
    writeFileSync(file, JSON.stringify(entry, null, 2) + '\n');
    entries.set(entry.candidateId, entry); return file;
}
async function evaluate(entry, phase, extra = {}) {
    const file = entryFile(entry), resultFile = resolve(directory, 'results', entry.candidateId + '.json');
    const expectedHash = sha(stable(entry.static));
    if (!existsSync(resultFile)) await new Promise((resolveWorker, reject) => {
        const child = spawn(process.execPath, ['scripts/run_gnn_profile_physics.mjs', file, directory],
            {cwd: process.cwd(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
        let error = '';
        child.stdout.on('data', value => process.stdout.write(value));
        child.stderr.on('data', value => {error += value.toString();});
        child.on('error', reject);
        child.on('exit', code => code === 0 ? resolveWorker() : reject(new Error(error || 'physics worker exit ' + code)));
    });
    const result = read(resultFile);
    assert.equal(result.staticSHA256, expectedHash);
    assert.equal(result.physicsSHA256, protocol.protectedHashes[protectedFiles[0]]);
    const row = {candidateId: entry.candidateId, phase, usage: passageUsage(entry.static.plan),
        ancestry: entry.ancestry, localExtension: entry.localExtension, ...extra, result};
    rows.push(row); saveProgress(); return row;
}
async function evaluateBatch(batch, phase) {
    for (let index = 0; index < batch.length; index += 2)
        await Promise.all(batch.slice(index, index + 2).map(entry => evaluate(entry, phase)));
}
function orderDiverse(candidates) {
    const buckets = new Map();
    for (const entry of candidates.sort((a, b) => a.candidateId.localeCompare(b.candidateId))) {
        const key = [entry.localExtension.kind, entry.localExtension.addedModel, entry.reuse.physicalBodies].join(':');
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push(entry);
    }
    const lists = [...buckets.values()], result = [];
    for (let rank = 0; lists.some(list => list[rank]); rank++)
        for (const list of lists) if (list[rank]) result.push(list[rank]);
    return result;
}

// Check the selected material setting against existing measured structures first.
const contexts = readFileSync('output/gnn-long-training/v1/data/qualified-contexts.jsonl', 'utf8')
    .trim().split('\n').map(JSON.parse);
const selectedContexts = [contexts.find(row => row.target === 1 && row.layers === 1 && row.total === 13 && row.kitNumber === 4),
    contexts.find(row => row.target === 1 && row.layers === 3 && row.total === 15 && row.kitNumber === 3)];
const applicability = [];
for (const context of selectedContexts.filter(Boolean)) {
    const value = packed(context.origin), entry = structuredClone(value.entry);
    entry.candidateId = 'grip1-check-' + entry.candidateId;
    entry.static.scheme.ball = structuredClone(protocol.ball);
    entry.applicability = {source: context.origin, kitNumber: context.kitNumber, oldTime_s: context.time_s};
    applicability.push(entry);
}
const variants = read('output/gnn-two-layer-reference/v1/candidates.json');
const alternative = variants.find(entry => entry.refinement.changed.some(change => change.id === 'start' && change.after === '4'));
if (alternative) {
    const entry = structuredClone(alternative); entry.candidateId = 'grip1-check-' + entry.candidateId;
    entry.static.scheme.ball = structuredClone(protocol.ball); applicability.push(entry);
}
const sideReturn = read('output/gnn-two-layer-reference/v2/candidates.json')[0];
if (sideReturn) {
    const entry = structuredClone(sideReturn); entry.candidateId = 'grip1-check-' + entry.candidateId;
    entry.static.scheme.ball = structuredClone(protocol.ball); applicability.push(entry);
}
write('applicability.json', applicability);
await evaluateBatch(applicability, 'parameter-applicability');

let parents = [root], stableCount = 0, maximumBodies = 5, testedGrowth = 0;
for (let wave = 1; wave <= protocol.limits.maximumWaves && parents.length; wave++) {
    const batch = [];
    for (const parent of parents) {
        const generatedResult = extendReuseReference(parent, input);
        generated += generatedResult.candidates.length;
        appendFileSync(resolve(directory, 'generation.jsonl'), JSON.stringify({wave, parentCandidateId: parent.candidateId,
            counts: generatedResult.counts}) + '\n');
        let selected = 0;
        for (const entry of orderDiverse(generatedResult.candidates)) {
            const key = nativeKey(entry.static.plan);
            if (seen.has(key)) continue;
            seen.add(key);
            entry.ancestry = {familyId: root.ancestry.familyId, parentCandidateId: parent.candidateId, depth: wave};
            batch.push(entry); selected++;
            if (selected >= protocol.limits.childrenPerParent) break;
        }
    }
    const remaining = protocol.limits.growthDefaultRuns - testedGrowth;
    if (remaining <= 0) break;
    const selected = batch.slice(0, remaining);
    console.log(JSON.stringify({phase: 'growth-wave', wave, parents: parents.length, generated, selected: selected.length}));
    await evaluateBatch(selected, 'growth'); testedGrowth += selected.length;
    const stable = selected.filter(entry => read(resolve(directory, 'results', entry.candidateId + '.json')).stable);
    stableCount += stable.length;
    maximumBodies = Math.max(maximumBodies, ...stable.map(entry => entry.reuse.physicalBodies));
    parents = stable.sort((a, b) => b.reuse.physicalBodies - a.reuse.physicalBodies
        || b.reuse.passageVisits - a.reuse.passageVisits || a.candidateId.localeCompare(b.candidateId))
        .slice(0, protocol.limits.stableParentsPerWave);
    if (stableCount >= protocol.limits.stableTarget && maximumBodies >= protocol.limits.desiredMaximumBodies) break;
}

// Give the lower-layer continuation its own finite coverage budget after the
// first successful front extensions, including true curved ground channels.
const lowerParents = [root, ...rows.filter(row => row.phase === 'growth' && row.result.stable
    && row.usage.physicalBodies === 6).slice(0, 2).map(row => entries.get(row.candidateId))];
const tailLists = lowerParents.map(parent => orderDiverse(extendReuseReference(parent, input).candidates
    .filter(entry => entry.localExtension.kind === 'append-after-reuse' && entry.localExtension.addedBodies === 1
        && !rows.some(row => row.candidateId === entry.candidateId))));
const tailBatch = [];
for (let rank = 0; tailLists.some(list => list[rank]); rank++) {
    for (const [index, list] of tailLists.entries()) {
        const entry = list[rank];
        if (!entry || tailBatch.some(old => old.candidateId === entry.candidateId)) continue;
        const parent = lowerParents[index];
        entry.ancestry = {familyId: root.ancestry.familyId, parentCandidateId: parent.candidateId,
            depth: (parent.ancestry?.depth ?? 0) + 1, coverage: 'lower-layer-tail'};
        tailBatch.push(entry);
    }
    if (tailBatch.length >= protocol.limits.tailCoverageRuns) break;
}
const tailSelected = tailBatch.slice(0, Math.min(protocol.limits.tailCoverageRuns,
    protocol.limits.growthDefaultRuns - testedGrowth));
console.log(JSON.stringify({phase: 'lower-layer-tail-coverage', selected: tailSelected.length}));
await evaluateBatch(tailSelected, 'growth'); testedGrowth += tailSelected.length;
const stableTail = tailSelected.filter(entry => read(resolve(directory, 'results', entry.candidateId + '.json')).stable);
if (stableTail.length && testedGrowth < protocol.limits.growthDefaultRuns) {
    const next = orderDiverse(extendReuseReference(stableTail[0], input).candidates)
        .filter(entry => !rows.some(row => row.candidateId === entry.candidateId))
        .slice(0, protocol.limits.growthDefaultRuns - testedGrowth);
    for (const entry of next) entry.ancestry = {familyId: root.ancestry.familyId,
        parentCandidateId: stableTail[0].candidateId, depth: stableTail[0].ancestry.depth + 1};
    await evaluateBatch(next, 'growth'); testedGrowth += next.length;
}

const caps = thirdLayerCaps(root, input);
write('third-layer-candidates.json', caps);
await evaluateBatch(caps.slice(0, protocol.limits.thirdLayerDefaultRuns), 'third-layer-attempt');
for (const file of protectedFiles) assert.equal(sha(readFileSync(file)), protocol.protectedHashes[file]);
saveProgress(true);
const finalStable = rows.filter(row => row.phase === 'growth' && row.result.stable);
console.log(JSON.stringify({completed: true, stableCount: finalStable.length,
    maximumBodies: Math.max(5, ...finalStable.map(row => row.usage.physicalBodies)), growthDefaultRuns: testedGrowth}));
