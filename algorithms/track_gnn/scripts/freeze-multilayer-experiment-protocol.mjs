import { readFileSync, writeFileSync, mkdirSync, existsSync, realpathSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { validateMultilayerExperimentProtocol, materializeProposedPhysics } from '../assets/vendor/motion-design/PhysicalMultilayerExperimentProtocol.js';
import { SOURCE_BASE, SOURCE_CONTEXT, SOURCE_MANIFEST_SHA256 } from '../assets/vendor/motion-design/PhysicalReuseReplayEvidence.js';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..'), sha = b => createHash('sha256').update(b).digest('hex');
export const PROTOCOL_FILE = 'assets/data/motion-design/physical_multilayer_experiment_protocol_p22_v1.json';
export const FREEZE_DIRECTORY = 'output/physical-multilayer-protocol/p22-v1';
export function freezeMultilayerExperimentProtocol({ verifyOnly = false } = {}) {
    if (typeof verifyOnly !== 'boolean') throw Error('invalid-P22-options');
    const input = readFileSync(resolve(root, PROTOCOL_FILE)), protocol = JSON.parse(input), scope = validateMultilayerExperimentProtocol(protocol);
    if (protocol.physics.baselineSourceBase !== SOURCE_BASE || protocol.physics.baselineContextHash !== SOURCE_CONTEXT
        || protocol.physics.baselineManifestSHA256 !== SOURCE_MANIFEST_SHA256) throw Error('P22-baseline-reference-mismatch');
    const baselineDirectory = resolve(root, SOURCE_BASE), manifestBytes = readFileSync(resolve(baselineDirectory, 'output-manifest.json'));
    if (sha(manifestBytes) !== SOURCE_MANIFEST_SHA256) throw Error('P22-baseline-manifest-mismatch');
    const manifest = JSON.parse(manifestBytes);
    for (const [f, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(baselineDirectory, f))) !== h) throw Error('P22-baseline-output-changed');
    const baseline = JSON.parse(readFileSync(resolve(baselineDirectory, 'context-manifest.json')));
    for (const [f, h] of Object.entries(baseline.sourceHashes)) if (sha(readFileSync(resolve(root, f))) !== h) throw Error('P22-baseline-runtime-changed');
    for (const [f, h] of Object.entries(baseline.assetHashes)) if (sha(readFileSync(resolve(root, 'assets/models/edited', f))) !== h) throw Error('P22-baseline-asset-changed');
    const proposed = materializeProposedPhysics(protocol, baseline.physics), body = {
        protocol, protocolSourceSHA256: sha(input), baselineContextFileSHA256: sha(readFileSync(resolve(baselineDirectory, 'context-manifest.json'))),
        validatorSourceSHA256: sha(readFileSync(resolve(root, 'assets/vendor/motion-design/PhysicalMultilayerExperimentProtocol.js'))),
        freezeScriptSHA256: sha(readFileSync(resolve(root, 'scripts/freeze-multilayer-experiment-protocol.mjs'))),
        proposedPhysics: proposed.physics, runtimeInstalled: false, sourceManifestSHA256: SOURCE_MANIFEST_SHA256
    }, protocolSHA256 = sha(JSON.stringify(body)), frozen = { version: protocol.version, protocolSHA256, ...body };
    const freeze = { version: 'P22-freeze-record-v1', protocolSHA256, status: 'confirmed-protocol-only',
        confirmedDecisions: protocol.decisionRecord, verifiedHistoricalFiles: Object.keys(manifest.files).length,
        verifiedHistoricalSources: Object.keys(baseline.sourceHashes).length, verifiedAssets: Object.keys(baseline.assetHashes).length,
        problemDefinitionComplete: scope.problemDefinitionComplete, proposedPhysicsChangedKeys: proposed.changedKeys,
        noLabelsOpened: true, newPhysicalRuns: 0, newTrainingSamples: 0, gnnTraining: false,
        runtimeInstalled: false, nextStage: 'implement-general-60s-observer-and-independent-family-geometry-preflight', formalTrainingEligible: false };
    const files = { 'frozen-protocol.json': JSON.stringify(frozen, null, 2) + '\n', 'freeze-record.json': JSON.stringify(freeze, null, 2) + '\n' };
    files['output-manifest.json'] = JSON.stringify({ protocolSHA256, files: Object.fromEntries(Object.entries(files).map(([f, t]) => [f, sha(t)])) }, null, 2) + '\n';
    const output = resolve(root, FREEZE_DIRECTORY);
    // One immutable directory per protocol version. A changed same-version input is rejected.
    for (const [f, text] of Object.entries(files)) {
        const file = resolve(output, f);
        if (existsSync(file)) { if (readFileSync(file, 'utf8') !== text) throw Error('P22-frozen-version-mismatch'); }
        else if (verifyOnly) throw Error('P22-protocol-not-frozen');
    }
    if (!verifyOnly) { mkdirSync(output, { recursive: true }); for (const [f, text] of Object.entries(files)) if (!existsSync(resolve(output, f))) writeFileSync(resolve(output, f), text, { flag: 'wx' }); }
    return { output, protocolSHA256, ...freeze };
}
if (process.argv[1] && pathToFileURL(realpathSync(resolve(process.argv[1]))).href === import.meta.url) {
    try {
        if (process.argv.slice(2).some(a => a !== '--verify-only')) throw Error('usage: node scripts/freeze-multilayer-experiment-protocol.mjs [--verify-only]');
        console.log(JSON.stringify(freezeMultilayerExperimentProtocol({ verifyOnly: process.argv.includes('--verify-only') }), null, 2));
    } catch (error) { console.error(error); process.exitCode = 1; }
}
