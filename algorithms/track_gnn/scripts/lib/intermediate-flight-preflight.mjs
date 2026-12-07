import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createIntermediateContract } from '../../assets/vendor/motion-design/IntermediateFlightObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';

export const P3_SOURCE = 'output/physical-receiver-search/v1/bfc591cf3b2a1ba6';
export const P3_CONTROL_ID = 'p3-88b076fdbd3b191ac2da';
export const INTERMEDIATE_PREFLIGHT_VERSION = 'cross-base-layer-interface-control-p25-v1';
const sha = b => createHash('sha256').update(b).digest('hex'), read = f => JSON.parse(readFileSync(f));
export function loadP3InterfaceBasis(root) {
    const dir = resolve(root, P3_SOURCE), manifest = read(resolve(dir, 'output-manifest.json')), context = read(resolve(dir, 'context-manifest.json'));
    if (manifest.physicalContextHash !== 'bfc591cf3b2a1ba617530621585c3cd8f420f04589d0092e3eead22a3414bbf9'
        || sha(JSON.stringify(context)) !== manifest.physicalContextHash) throw Error('P25-P3-context-mismatch');
    for (const [file, h] of Object.entries(manifest.files)) if (sha(readFileSync(resolve(dir, file))) !== h) throw Error('P25-P3-output-changed: ' + file);
    for (const [model, h] of Object.entries(context.assetHashes)) if (sha(readFileSync(resolve(root, 'assets/models/edited', model))) !== h) throw Error('P25-P3-asset-changed: ' + model);
    const candidate = read(resolve(dir, 'candidates.json')).candidates.find(c => c.candidateId === P3_CONTROL_ID);
    if (!candidate || candidate.functionalCount !== 6 || JSON.stringify(candidate.action) !== JSON.stringify({ forward: 0, lateral: 0, tail: 2 })) throw Error('P25-P3-interface-control-missing');
    return { candidate, manifestSHA256: sha(readFileSync(resolve(dir, 'output-manifest.json'))), physicalContextHash: manifest.physicalContextHash };
}
export function createIntermediateFixture({ root, evidence, basinEvidence, basis = loadP3InterfaceBasis(root) }) {
    const p = basis.candidate;
    const graph = buildNonuniformPhysicalGraph({ entities: p.graph.entities, workspace: { cols: 11, rows: 11, layers: 2 }, inventory: p.graph.inventory }, evidence);
    const body = { graph, walk: [...p.upperWalk, ...p.lowerWalk.slice(0, -1)], endChannelId: p.lowerWalk.at(-1),
        intermediateTransfers: [{ ...p.proposedFlight }], terminalTransfer: { type: 'contact' },
        taskId: 'p25-six-entity-intermediate-flight-interface-control', taskFamilyId: p.taskFamilyId,
        routeFamilyId: p.routeLineageId, routeLineageId: p.routeLineageId,
        ancestry: { candidateId: p.candidateId, physicalContextHash: basis.physicalContextHash, manifestSHA256: basis.manifestSHA256,
            purpose: 'historically-known-interface-control-not-unseen-test-not-copying-labels' },
        purpose: 'single-fixed-interface-smoke-before-120-batch', trainingEligible: false, formalTrainingEligible: false };
    const candidate = { version: INTERMEDIATE_PREFLIGHT_VERSION, candidateId: 'p25-' + sha(JSON.stringify(body)).slice(0, 20), ...body };
    const contract = createIntermediateContract(candidate, basinEvidence), release = auditPhysicalRelease(candidate, root);
    if (release.status !== 'reference-clearance-compatible') throw Error('P25-release-pending');
    return { candidate, release, geometryAudit: { functionalEntities: 6, supportEntities: graph.entities.length - 6,
        nonMKChannelVisits: candidate.walk.length, contactSegmentsVerified: true, intermediateTransfer: 'requires-rapier',
        plannedFunctionalBaseLayers: [...new Set(contract.nodes.map(n => n.placement.layer))].sort(),
        actualVisitedBaseLayers: null, captured: null, physicsVerified: false, runStatus: 'not-run', labelMask: false } };
}
export function validateIntermediateFixture(candidate, { root, evidence, basinEvidence }) {
    const expected = createIntermediateFixture({ root, evidence, basinEvidence });
    if (JSON.stringify(candidate) !== JSON.stringify(expected.candidate)) throw Error('P25-candidate-or-ancestry-mismatch');
    return true;
}
// Local necessary-condition audit for the P23/P24 CONTACT-ONLY lower grammar.
// This does not claim that arbitrary passive transfers or all possible layouts are infeasible.
export function auditSharedFaceObstruction(prior) {
    const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]], rows = [], pendingModels = new Set();
    for (const { candidate: c } of prior.candidates.filter(r => r.geometryAudit.plannedReusedEntities.length === 0)) {
        const upper = c.walk.map(id => c.graph.nodes.find(n => n.channelId === id)).filter(n => n.mode.entryLane === 'top'), upperIds = new Set(upper.map(n => n.instanceId));
        for (const n of upper) {
            const lower = c.graph.nodes.filter(v => v.instanceId === n.instanceId && (v.modelName === '4.glb' && v.modeId.includes('measured-middle')
                || ['7.glb', '8.glb', '9.glb', '10.glb'].includes(v.modelName) && v.modeId.includes('nonuniform')));
            if (!lower.length) { pendingModels.add(n.modelName); continue; }
            const faces = [n.mode.geometryPorts.input.opening, n.mode.outputDir];
            for (const l of lower) {
                const sharedFaces = [l.mode.geometryPorts.input.opening, l.mode.outputDir].filter(f => faces.includes(f));
                const occupiedNeighbours = sharedFaces.map(face => {
                    const delta = dirs[face], e = c.graph.entities.find(e => e.col === n.placement.col + delta[0] && e.row === n.placement.row + delta[1] && e.layer === n.placement.layer);
                    return { face, neighbourInstanceId: e?.instanceId ?? null, alreadyUpperVisited: !!e && upperIds.has(e.instanceId),
                        reservedDropCellInP24Recipe: e?.modelName === 'MK.glb' && n.channelId === c.walk.at(-1) && face === n.mode.outputDir };
                });
                rows.push({ candidateId: c.candidateId, instanceId: n.instanceId, topChannelId: n.channelId, lowerChannelId: l.channelId,
                    routeFamilyId: c.routeFamilyId, sharedFaces, occupiedNeighbours,
                    contactOnlyReuseNeedsAnotherUpperEntity: occupiedNeighbours.some(e => e.alreadyUpperVisited),
                    blockedByUpperOrRequiredDropInP24Recipe: occupiedNeighbours.some(e => e.alreadyUpperVisited || e.reservedDropCellInP24Recipe) });
            }
        }
    }
    return { version: 'shared-face-necessary-condition-audit-p25-v1', rows, inspectedDirectionalPairs: rows.length,
        blockedByUpperVisitedNeighbour: rows.filter(r => r.contactOnlyReuseNeedsAnotherUpperEntity).length,
        notBlockedByThisNecessaryCondition: rows.filter(r => !r.contactOnlyReuseNeedsAnotherUpperEntity).length,
        remainingPairsFacingRequiredDropCell: rows.filter(r => !r.contactOnlyReuseNeedsAnotherUpperEntity && r.blockedByUpperOrRequiredDropInP24Recipe).length,
        allPairsBlockedInP24DropExtensionRecipe: rows.length > 0 && rows.every(r => r.blockedByUpperOrRequiredDropInP24Recipe),
        excludedModelsWithoutLowerModesInThisGrammar: [...pendingModels].sort(),
        scope: 'P23 top layouts and P24 registered contact-only lower grammar, same base layer, no intermediate flight; not a global impossibility proof',
        protocolChanged: false, singleReuseGatePassed: false, newPhysicalRuns: 0, trainingEligible: false, formalTrainingEligible: false };
}
