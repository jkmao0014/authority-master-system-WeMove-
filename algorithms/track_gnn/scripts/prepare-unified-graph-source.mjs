import { readFileSync, mkdirSync, realpathSync } from 'node:fs';
import { resolve, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { loadCompletion, completionProtectedSnapshot } from './run-unified-physical-completion.mjs';
import { runtimeOptionsFor, P41_HASH } from './run-unified-physical-smoke.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { digest, json, read, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { validateUnifiedDevelopmentRecord } from './lib/unified-development-rapier.mjs';
import { createUnifiedContract } from '../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';
import { MK_BASIN_RULE } from '../assets/vendor/motion-design/MkBasinCapture.js';
import { buildNonuniformPhysicalGraph } from '../assets/vendor/motion-design/NonuniformPhysicalChannels.js';

export const P43_SOURCE = 'output/unified-physical-completion/p43-v1/258cb0c6ece168f1';
export const P43_QA = 'output/unified-physical-completion-qa/p43-v1/2026-10-22T04-27-36-340Z';
export const GRAPH_SOURCE_VERSION = 'unified-static-transfer-graph-source-p44-v1';
export const graphSourceSnapshot = () => ({ old: completionProtectedSnapshot(), p43: treeHashes(resolve(root, P43_SOURCE)), p43Qa: treeHashes(resolve(root, P43_QA)) });
const need = (v, why) => { if (!v) throw Error('P44-source-' + why); };
export function staticRegistry(evidence) {
    const modes = new Set();
    // Registry is enumerated from frozen GEOMETRY, never from val/test rows.
    for (const modelName of ['2.glb', '4.glb', '5.glb', '6.glb', '7.glb', '8.glb', '11.glb', 'MK.glb'])
        for (const rotation of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) {
            const graph = buildNonuniformPhysicalGraph({ entities: [{ instanceId: 'registry', modelName, col: 2, row: 2, layer: 0, rotation }],
                inventory: { [modelName]: 1 }, workspace: { cols: 5, rows: 5, layers: 2 } }, evidence);
            for (const node of graph.nodes) modes.add(node.modeId);
        }
    return { version: GRAPH_SOURCE_VERSION, origin: 'frozen-static-geometry-enumeration-before-tensor-conversion',
        model: ['UNK', ...Array.from({ length: 12 }, (_, i) => (i + 1) + '.glb'), 'MK.glb'], mode: ['NONE', 'UNK', ...[...modes].sort()],
        edge: ['UNK', 'entity-to-visit', 'visit-to-entity', 'sequence-contact', 'reverse-sequence-contact',
            'sequence-registered-flight', 'reverse-sequence-registered-flight', 'terminal-contact', 'reverse-terminal-contact',
            'terminal-passive-flight', 'reverse-terminal-passive-flight', 'entity-adjacency'],
        failure: ['UNK', 'captured', 'wrong-order', 'timeout', 'fell-out', 'stalled', 'missed-capture', 'execution-error', 'not-run'],
        validationOrTestUsedToFit: false, outcomeLabelsUsedToFit: false, formalTrainingEligible: false };
}
export async function prepareUnifiedGraphSource({ verifyOnly = false, ...extra } = {}) {
    need(typeof verifyOnly === 'boolean' && !Object.keys(extra).length, 'invalid-options-no-physics-or-training');
    const before = graphSourceSnapshot(), base = await loadCompletion(P43_SOURCE);
    const qaBytes = readFileSync(resolve(root, P43_QA, 'verification-report.json')), qa = JSON.parse(qaBytes);
    need(qa.allPassed === true && qa.totalTests === 699 && qa.frozenOldDataModelsAndAllPhysicalResultsUnchanged === true, 'P43-qa');
    const pointer = read(resolve(base.output, 'latest-report.json'));
    need(pointer.manifestSHA256 === '767195893c28593b91c6a55b0861b77340f84057ecce99f4ccf29c1f3298eba2', 'final-report-pin');
    const reportDir = resolve(base.output, pointer.reportDirectory), manifestBytes = readFileSync(resolve(reportDir, 'output-manifest.json'));
    need(digest(manifestBytes) === pointer.manifestSHA256, 'report-manifest'); const manifest = JSON.parse(manifestBytes);
    for (const [file, h] of Object.entries(manifest.files)) need(digest(readFileSync(resolve(reportDir, file))) === h, 'report-file');
    const index = readFileSync(resolve(reportDir, 'physical-results.jsonl'), 'utf8').trim().split('\n').map(s => JSON.parse(s));
    need(index.length === 60 && new Set(index.map(r => r.candidateId)).size === 60 && Object.keys(manifest.resultEnvelopes).length === 60, 'exact60');
    const rows = [];
    for (const planning of base.generation.rows) {
        const candidate = planning.candidate, item = index.find(r => r.candidateId === candidate.candidateId), ref = item?.resultReference;
        need(ref && item.reservedRole === planning.reservedRole && item.runStatus === 'completed' && item.labelMask === true, 'identity-role-or-status');
        const bytes = readFileSync(resolve(root, ref.recordFile)), envelope = JSON.parse(bytes), record = envelope.record;
        need(digest(bytes) === ref.envelopeSHA256 && manifest.resultEnvelopes[ref.recordFile] === ref.envelopeSHA256, 'result-file');
        const { envelopeSHA256, ...body } = envelope;
        need(digest(json(body)) === envelopeSHA256 && digest(json(record)) === envelope.recordSHA256, 'result-envelope');
        validateUnifiedDevelopmentRecord(record, candidate, runtimeOptionsFor({ ...base, physicalContextHash: record.physicalContextHash }, planning));
        need(json(record.evaluation) === json(item.evaluation) && record.physicalContextHash === item.physicalContextHash, 'physical-label-changed');
        const contract = createUnifiedContract(candidate, base.basinEvidence);
        const selected = [...contract.nodes, contract.end].map((n, index) => ({ index, instanceId: n.instanceId, physicalChannelId: n.physicalChannelId,
            modelName: n.modelName, modeId: n.modeId, input: n.input, output: n.output ?? null, baseLayer: n.placement.layer,
            rotation: n.placement.rotation, inputDir: n.mode.inputTravelDir, outputDir: n.terminal ? null : n.mode.outputDir, terminal: Boolean(n.terminal) }));
        const links = [...contract.semanticInput.transitions, { fromIndex: selected.length - 2, toIndex: selected.length - 1,
            type: 'terminal-' + contract.transferType, hardConstraintPassed: contract.transferType === 'contact' ? true : null,
            requireAirborneThenReceiverContact: contract.transferType === 'passive-flight', flightRegion: contract.terminalRegion }];
        rows.push({ candidateId: candidate.candidateId, taskId: candidate.taskId, taskFamilyId: candidate.taskFamilyId,
            routeFamilyId: candidate.routeFamilyId, routeLineageId: candidate.routeLineageId, structuralRootId: planning.structuralRootId,
            ancestry: candidate.ancestry, reservedRole: planning.reservedRole,
            static: { entities: candidate.graph.entities, visits: selected, transitions: links, workspace: candidate.graph.workspace,
                inventory: candidate.graph.inventory, initialPosition: planning.release.initialPosition, physics: contract.physics,
                basinEvidence: base.basinEvidence, basinRule: MK_BASIN_RULE, functionalEntityMaximum: 16,
                noOutcomeDerivedInputs: true },
            label: { runStatus: record.runStatus, evaluation: record.evaluation, executionError: null },
            provenance: { candidateSHA256: record.candidateSHA256, sourceContextHash: P41_HASH, cohortContextHash: base.physicalContextHash,
                physicalContextHash: record.physicalContextHash, sharedExecutionContractSHA256: base.context.sharedExecutionContractSHA256,
                originalEnvelope: ref.recordFile, originalEnvelopeSHA256: ref.envelopeSHA256, originalRecordSHA256: digest(json(record)) },
            formalTrainingEligible: false });
    }
    const payload = { version: GRAPH_SOURCE_VERSION, rows, registry: staticRegistry(base.evidence), reservation: base.reservation,
        semantics: { entityInventoryCountedOnce: true, repeatedEntityDifferentPhysicalHole: true, repeatedSameHoleAllowed: false,
            supportEntitiesIncluded: true, registeredFlightIsNotContact: true, originalLabelsUnchanged: true },
        testSetCreated: false, physicalTrialsExecuted: 0, formalTrainingEligible: false };
    const context = { version: GRAPH_SOURCE_VERSION, sourceContextHash: P41_HASH, physicalCohortContextHash: base.physicalContextHash,
        sharedExecutionContractSHA256: base.context.sharedExecutionContractSHA256, physicalReportSHA256: pointer.manifestSHA256,
        P43QaSHA256: digest(qaBytes), sourceSHA256: digest(json(payload)), sourceHashes: sourceTreeHashes(fileURLToPath(import.meta.url)),
        protectedSnapshotSHA256: digest(json(before)), originalResultHashes: manifest.resultEnvelopes,
        physicalTrialsExecuted: 0, trainingAuthorized: false, modelTestOpened: false, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/unified-graph-source/p44-v1', contextHash.slice(0, 16));
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    const files = { 'graph-source.json': json(payload), 'context.json': json(context) };
    for (const [f, c] of Object.entries(files)) immutable(resolve(output, f), c, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, digest(c)])) }), verifyOnly);
    need(json(graphSourceSnapshot()) === json(before), 'old-artifacts-changed');
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, graphs: rows.length,
        counts: base.reservation.counts, registryModes: payload.registry.mode.length, physicalTrialsExecuted: 0,
        trainingAuthorized: false, formalTrainingEligible: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const a = process.argv.slice(2); need(a.length === 1 && ['--prepare-only', '--verify-only'].includes(a[0]), 'usage: --prepare-only | --verify-only');
        console.log(JSON.stringify(await prepareUnifiedGraphSource({ verifyOnly: a[0] === '--verify-only' }), null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
