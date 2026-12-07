import { readFileSync, mkdirSync, existsSync, realpathSync } from 'node:fs';
import { resolve, relative, dirname, basename } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { root } from './run-balanced-physical-batch.mjs';
import { graphSourceSnapshot } from './prepare-unified-graph-source.mjs';
import { treeHashes } from './run-remaining-balanced-physical.mjs';
import { GEOMETRY_SOURCES } from './prepare-unified-physical-data.mjs';
import { read, json, digest, immutable, sourceTreeHashes } from './lib/physical-pilot-files.mjs';
import { VERSION, buildProtocol, validateProtocol, canonicalTurns, turnWord, resourceFingerprint,
    layoutFingerprint, plannedSlots, stable } from './lib/matched-time-data-protocol.mjs';

export const P46_DIRECTORY = 'output/unified-time-ranking-diagnosis/p46-v1/025ff355d38b6224';
export const P46_QA = 'output/unified-time-ranking-diagnosis-qa/p46-v1/2026-10-22T08-16-13-861Z';
export const P47_GEOMETRY_SOURCES = [...GEOMETRY_SOURCES,
    'output/unified-physical-data-preflight/p40-v1/e803fb181ab2da19/frozen-candidates.json',
    'output/complex-unified-data-preflight/p41-v1/a834f7746afeb707/frozen-candidates.json'];
const PROTECTED = [
    'output/unified-graph-source/p44-v1/aeeee92c4c2a9e11',
    'ml/data/unified-physical-graph/p44-v1/2ae86cd549d93ca4',
    'ml/experiments/unified-time-development/p45-v1/4e1847feb482432e',
    'output/unified-time-development-qa/p45-v1/2026-10-22T06-51-50-133Z', P46_DIRECTORY, P46_QA];
export const protocolProtectedSnapshot = () => ({ old: graphSourceSnapshot(),
    protected: Object.fromEntries(PROTECTED.map(d => [d, treeHashes(resolve(root, d))])) });
function verifiedFile(file) {
    const bytes = readFileSync(file), manifest = read(resolve(dirname(file), 'output-manifest.json'));
    if (manifest.files?.[basename(file)] !== digest(bytes)) throw Error('P47-source-manifest:' + file);
    return JSON.parse(bytes);
}
export function historicalGeometryIndex() {
    const aliases = new Set(), bySource = [], inputHashes = {};
    // P31-P33 predate per-directory output manifests. Their exact input bytes
    // are already pinned by the verified P41 context; do not invent new manifests.
    const historicalPins = verifiedFile(resolve(root, 'output/complex-unified-data-preflight/p41-v1/a834f7746afeb707/context.json')).inputGeometryHashes;
    for (const file of P47_GEOMETRY_SOURCES) {
        const bytes = readFileSync(resolve(root, file));
        if (historicalPins[file] && historicalPins[file] !== digest(bytes)) throw Error('P47-pinned-historical-geometry-hash');
        const payload = historicalPins[file] ? JSON.parse(bytes) : verifiedFile(resolve(root, file));
        const rows = Array.isArray(payload) ? payload : payload.candidates ?? payload.rows;
        if (!Array.isArray(rows)) throw Error('P47-history-geometry-array');
        for (const row of rows) {
            const candidate = row.candidate ?? row;
            const nodes = candidate.walk.map(id => candidate.graph.nodes.find(n => n.channelId === id));
            if (nodes.some(n => !n) || !nodes.length) throw Error('P47-history-selected-channel');
            const first = nodes[0];
            aliases.add('shape:' + canonicalTurns(turnWord(nodes)));
            aliases.add('resource:' + resourceFingerprint({ inventory: candidate.graph.inventory, workspace: candidate.graph.workspace,
                startModel: first.modelName, startMode: first.modeId ?? first.mode?.id }));
            aliases.add('layout:' + layoutFingerprint(candidate));
            for (const key of ['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId']) {
                const value = candidate[key] ?? row[key] ?? candidate.recipe?.[key];
                if (value) aliases.add(key + ':' + value);
            }
        }
        inputHashes[file] = digest(readFileSync(resolve(root, file)));
        bySource.push({ file, geometryRecords: rows.length, labelsUsed: false });
    }
    if (bySource.reduce((s, r) => s + r.geometryRecords, 0) !== 243) throw Error('P47-historical-geometry-count');
    return { version: VERSION, purpose: 'conservative-novel-holdout-exclusion-only-not-training-data',
        historicalGeometryRecords: 243, bySource, inputHashes, aliases: [...aliases].sort(),
        sealedCounterflow12Read: false, physicalOutcomeFieldsUsed: false, newCandidates: 0, formalTrainingEligible: false };
}
export function prepareMatchedProtocol({ verifyOnly = false, ...extra } = {}) {
    if (typeof verifyOnly !== 'boolean' || Object.keys(extra).length) throw Error('P47-no-generation-physics-training-or-split-overrides');
    const before = protocolProtectedSnapshot();
    const prior = verifiedFile(resolve(root, P46_QA, 'verification-report.json'));
    if (!prior.allPassed || prior.totalTests !== 801 || !prior.oldDataModelsPhysicalResultsP44P45Unchanged) throw Error('P47-P46-prerequisite');
    verifiedFile(resolve(root, P46_DIRECTORY, 'diagnostic-report.json'));
    const history = historicalGeometryIndex(), protocol = buildProtocol(); validateProtocol(protocol);
    const sourceHashes = sourceTreeHashes(fileURLToPath(import.meta.url));
    const context = { version: VERSION, protocolSHA256: digest(json(protocol)), geometryInputHashes: history.inputHashes,
        priorDiagnosticManifestSHA256: digest(readFileSync(resolve(root, P46_DIRECTORY, 'output-manifest.json'))),
        priorQaManifestSHA256: digest(readFileSync(resolve(root, P46_QA, 'output-manifest.json'))),
        protectedSnapshotSHA256: digest(json(before)), sourceHashes,
        candidatesGenerated: 0, physicalTrials: 0, trainingRuns: 0, newModelTestCreated: false, formalTrainingEligible: false };
    const contextHash = digest(json(context)), output = resolve(root, 'output/matched-time-data-protocol/p47-v1', contextHash.slice(0, 16));
    const freezeAtUtc = existsSync(resolve(output, 'freeze-record.json')) ? read(resolve(output, 'freeze-record.json')).freezeAtUtc : new Date().toISOString();
    const quality = { version: VERSION, protocolSchemaAndArithmeticValid: true, protocolFrozen: true,
        targets: protocol.targetsNotActualCounts, actual: { candidates: 0, train: 0, validation: 0, test: 0, roleAssignments: 0, physicalResults: 0, trainingRuns: 0 },
        plannedSlots: 36, slotsAreNotRealFamiliesOrCandidateAssignments: true,
        capacityAudit: 'not-run-requires-next-stage-real-geometry', geometryFeasibility: 'pending-not-proven',
        novelValidationCapacity: 'pending', novelTestCapacity: 'pending',
        frozenPhysicsAndLabelDefinition: true, historicalGeometryExclusionIndexed: true,
        noLegacyPhysicalLabelsUsedToCreateProtocolOrIndex: true, sealed12NotReadForProtocol: true,
        noCandidateGenerationThisStage: true, noLabelOrRoleChanges: true, formalTrainingEligible: false,
        readyForGeometryFeasibilityStage: true, readyForPhysics: false, readyForTraining: false,
        datasetComplete: false, independentTestCreated: false,
        blockingGates: ['real-four-route-same-task-pools', 'hard-pair-static-global-parity',
            'GLB/contact/flight/release-validity', '36-conservative-components-and-per-mechanism-capacity',
            'novel-validation-and-test-alias-exclusion', 'candidate-specific-immutable-role-manifest-before-labels'] };
    const files = { 'context.json': json(context), 'protocol.json': json(protocol),
        'planned-role-slots.json': json({ version: VERSION, plannedOnly: true, actualCandidateAssignments: {}, slots: plannedSlots() }),
        'historical-geometry-exclusion-index.json': json(history), 'quality-report.json': json(quality),
        'freeze-record.json': json({ contextHash, freezeAtUtc, protocolSHA256: context.protocolSHA256,
            beforeAnyMatchedV1CandidateOrLabel: true, actualCandidates: 0, physicalTrials: 0,
            candidateSpecificRolesFrozen: false, formalTrainingEligible: false }),
        'protected-before.json': json(before) };
    if (!verifyOnly) mkdirSync(output, { recursive: true });
    for (const [name, content] of Object.entries(files)) immutable(resolve(output, name), content, verifyOnly);
    immutable(resolve(output, 'output-manifest.json'), json({ contextHash, files: Object.fromEntries(Object.entries(files).map(([f, c]) => [f, digest(c)])) }), verifyOnly);
    if (stable(protocolProtectedSnapshot()) !== stable(before) || stable(sourceTreeHashes(fileURLToPath(import.meta.url))) !== stable(sourceHashes)) throw Error('P47-protected-data-or-source-changed');
    return { output: relative(root, output).replaceAll('\\', '/'), contextHash, protocolFrozen: true,
        targetCandidates: 144, targetTrain: 72, targetValidation: 36, targetTest: 36, targetStructuralComponents: 36,
        actualCandidates: 0, candidateSpecificRoleAssignments: 0, physicalTrials: 0, trainingRuns: 0,
        realGeometryCapacityProven: false, newIndependentTestCreated: false, historicalGeometryEntriesIndexed: 243,
        readyForGeometryFeasibilityStage: true, readyForPhysics: false, readyForTraining: false,
        oldDataModelsLabelsSplitsAndP46Unchanged: true, modelTestOpened: false, formalTrainingEligible: false };
}
if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) {
    try {
        const args = process.argv.slice(2);
        if (args.length !== 1 || !['--prepare-only', '--verify-only'].includes(args[0])) throw Error('P47-usage: --prepare-only | --verify-only');
        console.log(JSON.stringify(prepareMatchedProtocol({ verifyOnly: args[0] === '--verify-only' }), null, 2));
    } catch (e) { console.error(e.stack); process.exitCode = 1; }
}
