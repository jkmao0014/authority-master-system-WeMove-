import { readFileSync, mkdirSync, realpathSync } from 'node:fs';
import { resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadCombinationPilot, P33_PROTECTED } from './run-reuse-landing-pilot.mjs';
import { validateBalancedRecord } from './lib/balanced-batch-rapier.mjs';
import { validateReuseLandingRecord } from './lib/reuse-landing-rapier.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';

export const SOURCE_VERSION = 'expanded-physical-multichannel-source-p34-v1';
export const P33_DIRECTORY = 'output/physical-reuse-landing/p33-v1/8a919c62bd16f832';
export const P34_PROTECTED = [...P33_PROTECTED, P33_DIRECTORY];
const P30_SOURCE = 'output/physical-multichannel-graph-source/p30-v1/e981a448cc49d611';
const P30_GRAPH = 'ml/data/physical-multichannel-graph/p30-v1/82f82c2a0728f36f';
const PILOTS = [
    ['P31', 'output/physical-structural-coverage/p31-v1/8d5adf051a4e66a0', '15c18f86cc668ed50e3d945faffbe227802ba229c5c92e6d3db376d062e05d45', 12],
    ['P32', 'output/physical-return-mechanism/p32-v1/0a42a4078e6ce43e', '78186579adcb54e1a4a40204b8d71e8e80a37548f4583ebf6259e245f255b7d3', 12],
    ['P33', P33_DIRECTORY, '1b77b1e015714b431ad0d8e03d4f048859b715d5f5a0791e7df5f04d57ab8773', 6]
];
export const expandedSnapshot = () => Object.fromEntries(P34_PROTECTED.map(d => [d, treeHashes(resolve(root, d))]));
export function checkEnvelope(envelope, claim, expectedId, expectedContext) {
    const { envelopeSHA256, ...body } = envelope;
    if (digest(json(body)) !== envelopeSHA256 || digest(json(envelope.record)) !== envelope.recordSHA256
        || envelope.candidateId !== expectedId || envelope.contextHash !== expectedContext
        || claim.candidateId !== expectedId || claim.contextHash !== expectedContext || claim.nonce !== envelope.claimNonce
        || envelope.record.candidateId !== expectedId || envelope.record.physicalContextHash !== expectedContext) throw Error('P34-envelope-claim-identity-or-hash');
    return envelope.record;
}
export function validateInheritedRoles(rows, reservation, oldAssignments) {
    const ids = rows.map(r => r.candidate.candidateId), assignments = reservation.assignments;
    if (ids.length !== 150 || new Set(ids).size !== 150 || Object.keys(assignments).length !== 150
        || ids.some(id => !['train', 'validation', 'test'].includes(assignments[id]))) throw Error('P34-exact150-correspondence');
    const counts = { train: 0, validation: 0, test: 0 }, owners = new Map(), grouped = [];
    for (const row of rows) {
        const c = row.candidate, role = assignments[c.candidateId]; counts[role]++;
        for (const name of ['taskId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId']) for (const value of [c[name], c.ancestry?.[name]].filter(Boolean)) {
            const key = name + ':' + value;
            if (owners.has(key) && owners.get(key) !== role) throw Error('P34-lineage-leakage'); owners.set(key, role);
        }
        if (c.ancestry?.candidateId && assignments[c.ancestry.candidateId] && assignments[c.ancestry.candidateId] !== role) throw Error('P34-parent-role-leakage');
    }
    for (const group of reservation.groups) {
        if (new Set(group.candidateIds.map(id => assignments[id])).size !== 1 || group.candidateIds.some(id => !ids.includes(id))
            || group.candidateIds.some(id => assignments[id] !== group.split)) throw Error('P34-connected-group-leakage');
        grouped.push(...group.candidateIds);
    }
    if (grouped.length !== 150 || new Set(grouped).size !== 150) throw Error('P34-group-coverage');
    if (Object.entries(oldAssignments).some(([id, role]) => assignments[id] !== role)
        || JSON.stringify(counts) !== JSON.stringify({ train: 97, validation: 36, test: 17 })) throw Error('P34-old-roles-changed-no-resplit');
    return counts;
}
export async function prepareExpandedSource({ verifyOnly = false, log = () => {}, ...unsupported } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(unsupported).length) throw Error('P34-invalid-options');
    const before = expandedSnapshot(), base = await loadCombinationPilot(P33_DIRECTORY);
    const oldManifest = read(resolve(root, P30_SOURCE, 'output-manifest.json'));
    if (oldManifest.contextHash !== 'e981a448cc49d611d2abf9725c9bba3fbf3b9cbc7e4a6a6a7e27fa627d1c00cd') throw Error('P34-P30-source-context');
    for (const [f, h] of Object.entries(oldManifest.files)) if (digest(readFileSync(resolve(root, P30_SOURCE, f))) !== h) throw Error('P34-P30-source-file');
    const old = read(resolve(root, P30_SOURCE, 'graph-source.json')), all = [...base.oldRows, ...base.parentDatasetRows, ...base.rows];
    const oldSplit = read(resolve(root, P30_GRAPH, 'dataset-split.json'));
    const counts = validateInheritedRoles(all, base.reservation, oldSplit.assignments), byId = new Map(all.map(r => [r.candidate.candidateId, r]));
    const sources = old.rows.map(r => ({ planning: byId.get(r.planning.candidate.candidateId), phase: 'P27-P29',
        envelope: r.label.sourceEnvelope, envelopeSHA256: r.label.sourceEnvelopeSHA256, physicalContextHash: r.label.physicalContextHash }));
    for (const [phase, directory, expected, n] of PILOTS) {
        const pointer = read(resolve(root, directory, 'latest-report.json'));
        if (pointer.manifestSHA256 !== expected || pointer.reportDirectory !== 'reports/' + expected) throw Error('P34-final-report-pin');
        const bytes = readFileSync(resolve(root, directory, pointer.reportDirectory, 'output-manifest.json'));
        if (digest(bytes) !== expected) throw Error('P34-final-manifest-hash');
        const manifest = JSON.parse(bytes);
        for (const [f, h] of Object.entries(manifest.files)) if (digest(readFileSync(resolve(root, directory, pointer.reportDirectory, f))) !== h) throw Error('P34-final-report-file');
        if (Object.keys(manifest.resultEnvelopes).length !== n) throw Error('P34-pilot-result-count');
        for (const [f, h] of Object.entries(manifest.resultEnvelopes)) {
            const envelope = directory + '/' + f, record = read(resolve(root, envelope));
            sources.push({ planning: byId.get(record.candidateId), phase, envelope, envelopeSHA256: h, physicalContextHash: pointer.physicalContextHash });
        }
    }
    if (sources.length !== 150 || new Set(sources.map(s => s.planning?.candidate.candidateId)).size !== 150) throw Error('P34-result-coverage');
    const rows = [];
    for (const s of sources) {
        if (!s.planning || digest(readFileSync(resolve(root, s.envelope))) !== s.envelopeSHA256) throw Error('P34-result-file-or-planning');
        const id = s.planning.candidate.candidateId, claimFile = s.envelope.replace('/results/', '/claims/');
        const record = checkEnvelope(read(resolve(root, s.envelope)), read(resolve(root, claimFile)), id, s.physicalContextHash);
        const finite = value => { if (typeof value === 'number' && !Number.isFinite(value)) throw Error('P34-nonfinite'); if (value && typeof value === 'object') Object.values(value).forEach(finite); };
        finite(record);
        const validator = s.phase === 'P33' ? validateReuseLandingRecord : validateBalancedRecord;
        validator(record, s.planning.candidate, { ...base, physicalContextHash: s.physicalContextHash });
        if (record.runStatus !== 'completed' || record.evaluation?.labelMask !== true || JSON.stringify(record.physics) !== JSON.stringify(base.context.physics)) throw Error('P34-incomplete-or-physics-mismatch');
        rows.push({ planning: s.planning, phase: s.phase, label: { runStatus: record.runStatus, evaluation: record.evaluation, executionError: record.executionError,
            physicalContextHash: s.physicalContextHash, sourceEnvelope: s.envelope, sourceEnvelopeSHA256: s.envelopeSHA256,
            recordSHA256: digest(json(record)), engine: record.engine, engineVersion: record.engineVersion,
            observerVersion: record.evaluation.observerVersion, labelVersion: record.evaluation.labelVersion } });
        if (rows.length % 25 === 0) log('只读轨迹复核 ' + rows.length + '/150；新增仿真0');
    }
    rows.sort((a, b) => a.planning.candidate.candidateId.localeCompare(b.planning.candidate.candidateId, 'en'));
    const source = { version: SOURCE_VERSION, physics: base.context.physics, registry: old.registry,
        registrySourceSHA256: digest(json(old.registry)), rows, groups: base.reservation.groups, assignments: base.reservation.assignments,
        inheritedSplitCounts: counts, previousAssignments: oldSplit.assignments, roleProvenance: {
            source: P33_DIRECTORY + '/inherited-role-reservation.json', sha256: digest(readFileSync(resolve(root, P33_DIRECTORY, 'inherited-role-reservation.json'))),
            policy: 'inherit-existing-development-roles-no-new-random-split', p30Graph: P30_GRAPH,
            p30SplitSHA256: digest(readFileSync(resolve(root, P30_GRAPH, 'dataset-split.json'))), newIndependentTestFamilies: 0 },
        labelPolicy: 'retain-each-original-observer-and-label-version-no-retrospective-relabeling',
        physicalTrialsExecuted: 0, gnnTrainingExecuted: false, trainingEligible: false, formalTrainingEligible: false };
    if (JSON.stringify(expandedSnapshot()) !== JSON.stringify(before)) throw Error('P34-old-artifacts-changed');
    const context = { version: SOURCE_VERSION, sourceSHA256: digest(json(source)), oldArtifacts: before,
        sourceHashes: sourceTreeHashes(fileURLToPath(import.meta.url)), physicsSHA256: digest(json(source.physics)),
        inheritedRolesSHA256: digest(json(source.assignments)), physicalTrialsExecuted: 0, optimizerSteps: 0, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/expanded-physical-graph-source/p34-v1', contextHash.slice(0, 16));
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const files = { 'graph-source.json': json(source), 'context-manifest.json': json(context) };
    for (const [f, content] of Object.entries(files)) immutable(resolve(output, f), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([f, content]) => [f, digest(content)])) }), verifyOnly);
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, candidates: rows.length, splitCounts: counts, physicalTrialsExecuted: 0, formalTrainingEligible: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try { const a = process.argv.slice(2); if (a.length > 1 || a.some(v => v !== '--verify-only')) throw Error('usage: node scripts/prepare-expanded-physical-source.mjs [--verify-only]');
        console.log(JSON.stringify(await prepareExpandedSource({ verifyOnly: a.includes('--verify-only'), log: console.error }), null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
