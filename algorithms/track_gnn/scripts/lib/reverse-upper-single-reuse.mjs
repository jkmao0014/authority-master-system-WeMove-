import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { loadGlbCollisionMesh } from './glb-collision-mesh.mjs';
import { certifyStraightCorridor } from './four-lower-geometry-evidence.mjs';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { NONUNIFORM_ASSET_HASHES, buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { supportedChannelModes, validateChannelWalk } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';

export const REVERSE_UPPER_VERSION = 'measured-reverse-upper-p26-v1';
export const SINGLE_REUSE_VERSION = 'reverse-start-single-entity-reuse-p26-v1';
export const REVERSE_PROOF_HASHES = Object.freeze({
    '9.glb': '3804526c93a3bffc65e5118d12a7677d738f0277baabf5ca325318bf66bfa8db',
    '10.glb': '576572eea59bc17dc87d1ea3a72e264c0a2186dffa9824c2a711b5da95c5dd12'
});
const hash = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const models = ['9.glb', '10.glb'];
function sourceTop(modelName, rotation = 0) {
    const modes = supportedChannelModes({ modelName, rotation }).filter(m => m.entryLane === 'top' && m.ability === 'straight');
    if (!models.includes(modelName) || modes.length !== 1) throw Error('P26-unregistered-upper-source'); return modes[0];
}
export function measureReverseUpperEvidence(root, modelName) {
    const source = sourceTop(modelName), mesh = loadGlbCollisionMesh(resolve(root, 'assets/models/edited', modelName));
    if (mesh.sha256 !== NONUNIFORM_ASSET_HASHES[modelName]) throw Error('P26-asset-changed');
    // A bounded GEOMETRY witness only: never used as a ball trajectory or release position.
    // Keep the entire scan, choose the first passing center; do not fit to Rapier outcomes.
    const attempts = [1.5, 1, .5, 0].map(offset => certifyStraightCorridor(mesh, { axis: 'z', centerY: mesh.bounds.max[1] - offset }));
    const chosenIndex = attempts.findIndex(c => c.passed), corridor = attempts[chosenIndex];
    if (!corridor) throw Error('P26-no-upper-clearance-witness');
    const controls = { solidBand: certifyStraightCorridor(mesh, { axis: 'z', centerY: 12 }),
        wrongAxis: certifyStraightCorridor(mesh, { axis: 'x', centerY: corridor.centerY }),
        oversizedBall: certifyStraightCorridor(mesh, { axis: 'z', centerY: corridor.centerY, radius: 10 }) };
    const body = { version: REVERSE_UPPER_VERSION, modelName, assetSHA256: mesh.sha256, triangleCount: mesh.triangleCount,
        sourceModeId: source.id, originalPorts: source.geometryPorts, bounds: mesh.bounds, attempts, chosenIndex, corridor, controls,
        directionArgument: 'reverse-of-the-same-static-straight-corridor-not-a-claim-of-dynamic-symmetry',
        geometryStatus: 'verified-static-clearance', dynamicsStatus: 'requires-new-real-Rapier-no-guidance', formalTrainingEligible: false };
    const result = { ...body, proofSHA256: hash(body) }; validateProofBody(result); return result;
}
function validateProofBody(e) {
    const { proofSHA256, ...body } = e, c = e.corridor, source = sourceTop(e.modelName);
    if (proofSHA256 !== hash(body) || e.version !== REVERSE_UPPER_VERSION || e.assetSHA256 !== NONUNIFORM_ASSET_HASHES[e.modelName]
        || e.sourceModeId !== source.id || JSON.stringify(e.originalPorts) !== JSON.stringify(source.geometryPorts)
        || e.geometryStatus !== 'verified-static-clearance' || e.formalTrainingEligible !== false) throw Error('P26-invalid-upper-evidence');
    if (e.attempts.length !== 4 || e.chosenIndex !== e.attempts.findIndex(c => c.passed)
        || JSON.stringify(e.attempts[e.chosenIndex]) !== JSON.stringify(c) || !c.passed || c.radius !== 7.92 || c.axis !== 'z'
        || c.cross !== 0 || c.interval !== 1 || c.samples.length !== 49 || c.centerRayHits.length
        || Math.abs(c.sampledMinimum - Math.min(...c.samples.map(p => p.clearance))) > 1e-8
        || Math.abs(c.continuousLowerBound - (c.sampledMinimum - .5)) > 1e-8 || c.continuousLowerBound <= c.radius
        || Object.values(e.controls).some(c => c.passed !== false)) throw Error('P26-unproved-clearance');
    for (const port of [source.geometryPorts.input.point, source.geometryPorts.output.point]) {
        if (Math.abs(port.x) > 1e-7 || Math.abs(Math.abs(port.z) - .5) > 1e-7
            || Math.abs(.5 + c.centerY / 48 - port.y - .165) > .16) throw Error('P26-witness-outside-original-port-band');
    }
    return true;
}
export function validateReverseUpperEvidence(e) {
    validateProofBody(e);
    if (e.proofSHA256 !== REVERSE_PROOF_HASHES[e.modelName]) throw Error('P26-unregistered-upper-proof'); return true;
}
export function addReverseUpperChannels(graph, proofs) {
    for (const entity of graph.entities.filter(e => models.includes(e.modelName))) {
        const proof = proofs[entity.modelName]; validateReverseUpperEvidence(proof);
        const source = graph.nodes.find(n => n.instanceId === entity.instanceId && n.modeId === sourceTop(entity.modelName, entity.rotation).id);
        if (!source) throw Error('P26-source-node-missing');
        const gp = source.mode.geometryPorts, inputOpening = source.mode.outputDir, outputDir = source.mode.geometryPorts.input.opening;
        const id = entity.modelName + ':p26-reverse-top:' + Math.round(entity.rotation / (Math.PI / 2));
        if (graph.nodes.some(n => n.channelId === entity.instanceId + '@' + id)) throw Error('P26-duplicate-reverse-mode');
        const mode = { ...source.mode, id, inputOpening, inputTravelDir: (inputOpening + 2) % 4, outputDir, outputOpening: outputDir,
            geometryEvidenceSHA256: proof.proofSHA256, geometryCalibrationVersion: REVERSE_UPPER_VERSION,
            dynamicsStatus: 'requires-rapier-no-guidance',
            geometryPorts: { input: { ...gp.output, kind: 'input', opening: inputOpening, direction: inputOpening },
                output: { ...gp.input, kind: 'output', opening: outputDir, direction: outputDir } } };
        const channelId = entity.instanceId + '@' + id;
        // Preserve alias identity: forward and reverse are the SAME physical hole.
        graph.nodes.push({ ...source, channelId, modeId: id, mode, placement: { ...source.placement, mode, modeId: id },
            input: { ...source.output }, output: { ...source.input } });
        graph.membershipEdges.push({ from: entity.instanceId, to: channelId, type: 'entity-has-channel' });
    }
    graph.edges = [];
    for (const a of graph.nodes) for (const b of graph.nodes) {
        if (a.instanceId === b.instanceId) continue; const geometry = measuredPortConnection(a, b);
        if (geometry.ok) graph.edges.push({ from: a.channelId, to: b.channelId, type: 'port-contact', geometry });
    }
    graph.geometryVersion += '+' + REVERSE_UPPER_VERSION; graph.gnnStatus = 'not-trained-for-P26-reverse-upper-schema'; return graph;
}
export function createSingleReuseFixtures({ root, evidence, basinEvidence, proofs }) {
    for (const model of models) validateReverseUpperEvidence(proofs[model]);
    return models.map(modelName => {
        const upper = [
            { instanceId: 'start', modelName, col: 3, row: 3, layer: 1, rotation: 0 },
            ...[['turn-0', '7.glb', 3, 2, 3, 0], ['straight-0', '2.glb', 4, 2, 0, 0], ['turn-1', '7.glb', 5, 2, 0, 1],
                ['straight-1', '2.glb', 5, 3, 1, 1], ['straight-2', '2.glb', 5, 4, 1, 1], ['turn-2', '7.glb', 5, 5, 1, 2],
                ['straight-3', '2.glb', 4, 5, 2, 2], ['turn-3', '7.glb', 3, 5, 2, 3], ['drop', '11.glb', 3, 4, 3, 3]].map(([instanceId, m, col, row, from, to]) => {
                    const options = [0, Math.PI / 2, Math.PI, -Math.PI / 2].flatMap(rotation => supportedChannelModes({ modelName: m, rotation })
                        .filter(mode => mode.entryLane === 'top' && mode.inputTravelDir === from && mode.outputDir === to && (m !== '11.glb' || mode.ability === 'drop')));
                    if (!options.length) throw Error('P26-upper-mode-missing');
                    return { instanceId, modelName: m, col, row, layer: 1, rotation: options[0].rotation };
                }) ];
        const endDir = modelName === '9.glb' ? 0 : 2, endMode = [0, Math.PI / 2, Math.PI, -Math.PI / 2]
            .flatMap(rotation => supportedChannelModes({ modelName: 'MK.glb', rotation })).find(m => m.inputTravelDir === endDir);
        const mk = { instanceId: 'mk', modelName: 'MK.glb', col: modelName === '9.glb' ? 4 : 2, row: 3, layer: 0, rotation: endMode.rotation };
        const entities = [...upper, mk, ...upper.map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
        const inventory = { '1.glb': 10, '2.glb': 4, '7.glb': 4, '9.glb': 1, '10.glb': 1, '11.glb': 1, 'MK.glb': 1 };
        const graph = addReverseUpperChannels(buildNonuniformPhysicalGraph({ entities, inventory, workspace: { cols: 11, rows: 11, layers: 2 } }, evidence), proofs);
        const directions = [[3, 3], [3, 0], [0, 0], [0, 1], [1, 1], [1, 1], [1, 2], [2, 2], [2, 3], [3, 3]];
        const topNodes = upper.map((e, i) => graph.nodes.find(n => n.instanceId === e.instanceId && n.mode.inputTravelDir === directions[i][0]
            && n.mode.outputDir === directions[i][1] && (i === 0 ? n.modeId.includes('p26-reverse-top')
                : n.mode.entryLane === 'top' && (e.modelName !== '11.glb' || n.mode.ability === 'drop'))));
        const lower = graph.nodes.find(n => n.instanceId === 'start' && n.modeId.includes('nonuniform') && n.mode.inputTravelDir === 3 && n.mode.outputDir === endDir);
        const end = graph.nodes.find(n => n.instanceId === 'mk' && n.modeId === endMode.id);
        if (topNodes.some(n => !n) || !lower || !end) throw Error('P26-channel-selection-missing');
        const walk = [...topNodes, lower].map(n => n.channelId), walkAudit = validateChannelWalk(graph, walk, { requireMK: false });
        if (JSON.stringify(walkAudit.reusedEntities) !== JSON.stringify(['start'])) throw Error('P26-not-exactly-one-reused-entity');
        const body = { graph, walk, endChannelId: end.channelId, terminalTransfer: { type: 'passive-flight' },
            proposedFlight: { from: lower.channelId, to: end.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null },
            taskId: 'p26-single-reuse-' + modelName, taskFamilyId: 'p26-shared-inventory-start-reverse-family',
            routeFamilyId: 'p26-four-turn-reverse-start-return-family', routeLineageId: 'p26-four-turn-reverse-start-return-lineage',
            reverseProofSHA256: proofs[modelName].proofSHA256, purpose: 'two-fixed-development-interface-trials-before-120',
            trainingEligible: false, formalTrainingEligible: false };
        const candidate = { version: SINGLE_REUSE_VERSION, candidateId: 'p26-' + hash(body).slice(0, 20), ...body };
        const contract = createGeneralObserverContract(candidate, basinEvidence), release = auditPhysicalRelease(candidate, root);
        if (release.status !== 'reference-clearance-compatible') throw Error('P26-reverse-start-release-pending');
        return { candidate, release, geometryAudit: { functionalEntities: upper.length + 1, supportEntities: upper.length,
            channelVisitsIncludingMK: walk.length + 1, plannedReusedEntities: contract.plannedReusedEntities,
            status: 'contact-walk-and-reverse-evidence-verified-terminal-flight-requires-rapier',
            actualReusedEntities: null, physicsVerified: false, captured: null }, runStatus: 'not-run', captureLabel: null, labelMask: false };
    });
}
export function validateSingleReuseCandidate(candidate, args) {
    const expected = createSingleReuseFixtures(args).find(r => r.candidate.candidateId === candidate.candidateId);
    if (!expected || JSON.stringify(expected.candidate) !== JSON.stringify(candidate)) throw Error('P26-candidate-or-proof-mismatch'); return true;
}
