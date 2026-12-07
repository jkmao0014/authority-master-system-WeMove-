import { supportedChannelModes } from '../../assets/vendor/motion-design/PhysicalChannelPlanning.js';
import { measuredFourLowerModes, measuredPortConnection } from '../../assets/vendor/motion-design/MeasuredPhysicalChannels.js';
import { nonuniformChannelModes, buildNonuniformPhysicalGraph } from '../../assets/vendor/motion-design/NonuniformPhysicalChannels.js';
import { createGeneralObserverContract } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { auditPhysicalRelease } from './physical-release-audit.mjs';
import { hash, physicalLayoutSignature } from './multilayer-batch-candidates.mjs';

export const COUNTERFLOW_VERSION = 'ordinary-upper-opposite-lower-holdout-preflight-p35-v1';
export const COUNTERFLOW_SEED = 20261023;
export const COUNTERFLOW_FAMILY = 'p35-ordinary-upper-counterflow-reuse-family';
export const STOCK = Object.freeze({ '1.glb': 16, '2.glb': 16, '4.glb': 8, '5.glb': 8, '6.glb': 8, '7.glb': 8, '8.glb': 8, '9.glb': 2, '10.glb': 2, '11.glb': 2, 'MK.glb': 1 });
const rotations = [0, Math.PI / 2, Math.PI, -Math.PI / 2], dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0, cell = e => e.col + ',' + e.row;
export function counterflowWitnesses(candidate) {
    const nodes = candidate.walk.map(id => candidate.graph.nodes.find(n => n.channelId === id));
    return nodes.flatMap((a, upperIndex) => !a || !['9.glb', '10.glb'].includes(a.modelName) || a.mode.entryLane !== 'top'
        || a.modeId.includes('p26-reverse') ? [] : nodes.flatMap((b, lowerIndex) => lowerIndex <= upperIndex || b.instanceId !== a.instanceId
            || b.mode.entryLane === 'top' || (b.mode.inputTravelDir - a.mode.inputTravelDir + 4) % 4 !== 2 ? []
            : [{ instanceId: a.instanceId, modelName: a.modelName, upperIndex, lowerIndex, upperMode: a.modeId, lowerMode: b.modeId,
                relativeIncomingDirection: 'opposite', samePhysicalHole: a.physicalChannelId === b.physicalChannelId }]));
}
function placed(e, mode) {
    const world = p => p && ({ x: e.col + .5 + p.x, y: e.layer + p.y, z: e.row + .5 + p.z });
    const key = p => [p.x, p.y, p.z].map(v => Number(v.toFixed(8))).join(',');
    return { channelId: e.instanceId + '@' + mode.id, physicalChannelId: e.instanceId + ':' + [key(mode.geometryPorts.input.point), mode.geometryPorts.output ? key(mode.geometryPorts.output.point) : 'MK'].sort().join('|'),
        instanceId: e.instanceId, modelName: e.modelName, modeId: mode.id, mode, placement: { ...e, mode, modeId: mode.id },
        input: world(mode.geometryPorts.input.point), output: world(mode.geometryPorts.output?.point), terminal: mode.terminal === true };
}
function makeModeRegistry(evidence) {
    const top = new Map(), lower = new Map();
    for (const model of ['2.glb', '4.glb', '7.glb', '8.glb', '9.glb', '10.glb', '11.glb', 'MK.glb']) for (const rotation of rotations) {
        const modes = supportedChannelModes({ modelName: model, rotation }).filter(m => m.entryLane === 'top' || m.terminal);
        for (const m of modes) {
            const key = [model, m.inputTravelDir, m.outputDir ?? 'MK'].join(':');
            if (!top.has(key)) top.set(key, m);
        }
        lower.set(model + ':' + rotation, model === '4.glb' ? measuredFourLowerModes(rotation, evidence.fourEvidence)
            : evidence.curveEvidence[model] ? nonuniformChannelModes(rotation, evidence.curveEvidence[model]) : []);
    }
    return { top: (model, from, to) => top.get([model, from, to ?? 'MK'].join(':')), lower };
}
export function generateCounterflowHoldout(args, historicalCandidates) {
    if (historicalCandidates.some(c => counterflowWitnesses(c).length)) throw Error('P35-counterflow-already-observed-no-new-holdout-claim');
    const registry = makeModeRegistry(args.evidence), previous = new Set(historicalCandidates.map(physicalLayoutSignature));
    const pool = new Map(), rejected = { invalidTerminal: 0, oldLayout: 0, releasePending: 0 }, counters = [];
    const inside = e => e.col >= 1 && e.col <= 9 && e.row >= 1 && e.row <= 9;
    const lowNodes = entities => entities.flatMap(e => registry.lower.get(e.modelName + ':' + e.rotation).map(m => placed(e, m)));
    function admit(entities, upper, lower, config, mirrorParent = null) {
        const ns = [...upper, ...lower], last = ns.at(-1), dir = last.mode.outputDir;
        if (!lower.some(n => n.instanceId === 'start' && n.mode.inputTravelDir === 3) || new Set(lower.map(n => n.instanceId)).size < 2) return;
        const mk = { instanceId: 'mk', modelName: 'MK.glb', col: last.placement.col + dirs[dir][0], row: last.placement.row + dirs[dir][1], layer: 0,
            rotation: registry.top('MK.glb', dir, null).rotation };
        if (!inside(mk) || entities.some(e => cell(e) === cell(mk)) || entities.length + 1 > 16) { rejected.invalidTerminal++; return; }
        const functional = [...entities, mk], all = [...functional, ...entities.map(e => ({ instanceId: 'support-' + e.instanceId, modelName: '1.glb', col: e.col, row: e.row, layer: 0, rotation: 0 }))];
        const graph = buildNonuniformPhysicalGraph({ entities: all, inventory: STOCK, workspace: { cols: 11, rows: 11, layers: 2 } }, args.evidence);
        const end = graph.nodes.find(n => n.instanceId === 'mk' && n.terminal), walk = ns.map(n => n.channelId);
        const taskInput = { inventory: graph.inventory, workspace: graph.workspace, startModel: ns[0].modelName, startMode: ns[0].modeId,
            initialization: 'frozen-baseline-above-GLB-bounds' }, taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
        const body = { graph, walk, endChannelId: end.channelId, terminalTransfer: { type: 'passive-flight' },
            proposedFlight: { from: walk.at(-1), to: end.channelId, type: 'passive-flight-candidate', geometryStatus: 'requires-rapier', hardConstraintPassed: null },
            taskId: taskFamilyId + '-development', taskFamilyId, routeFamilyId: COUNTERFLOW_FAMILY, routeLineageId: COUNTERFLOW_FAMILY + '-lineage',
            ancestry: mirrorParent ? { candidateId: mirrorParent.candidateId, taskFamilyId: mirrorParent.taskFamilyId,
                routeFamilyId: mirrorParent.routeFamilyId, routeLineageId: mirrorParent.routeLineageId, relationship: 'registered-mode-mirror-within-new-heldout-family-not-independent' } : null,
            mechanism: 'ordinary-top-opposite-lower-reuse', recipe: { kind: 'from-scratch-bounded-geometry-search', config, seed: COUNTERFLOW_SEED },
            generationPurpose: 'predeclared-future-structural-holdout-not-opened', trainingEligible: false, formalTrainingEligible: false };
        const candidate = { version: COUNTERFLOW_VERSION, candidateId: 'p35-' + hash(body).slice(0, 20), ...body };
        const contract = createGeneralObserverContract(candidate, args.basinEvidence), release = auditPhysicalRelease(candidate, args.root);
        if (release.status !== 'reference-clearance-compatible') { rejected.releasePending++; return; }
        const signature = physicalLayoutSignature(candidate);
        if (previous.has(signature)) { rejected.oldLayout++; return; }
        if (!pool.has(signature)) pool.set(signature, { candidate, release, signature, witnesses: counterflowWitnesses(candidate),
            geometryAudit: { functionalEntities: functional.length, supportEntities: all.length - functional.length, visitsIncludingMK: walk.length + 1,
                plannedReusedEntities: contract.plannedReusedEntities, contactWalkVerified: true, terminalTransfer: 'passive-flight-pending-physics',
                physicsVerified: false, actualVisitedBaseLayers: null }, runStatus: 'not-run', captureLabel: null, labelMask: false });
    }
    for (const startModel of ['9.glb', '10.glb']) for (const turnModel of ['7.glb', '8.glb']) {
        const config = { startModel, turnModel }, count = { ...config, upperExpanded: 0, lowerExpanded: 0, poolBefore: pool.size, maxUpperExpanded: 6000, maxLowerExpanded: 100000 };
        const firstMode = supportedChannelModes({ modelName: startModel, rotation: 0 }).find(m => m.entryLane === 'top');
        const first = { instanceId: 'start', modelName: startModel, col: 4, row: 3, layer: 1, rotation: 0 };
        function close(entities, upper) {
            if (count.lowerExpanded >= count.maxLowerExpanded || entities.length >= 15) return;
            const last = upper.at(-1), dir = last.mode.outputDir, dropMode = registry.top('11.glb', dir, dir);
            const drop = { instanceId: 'drop', modelName: '11.glb', col: last.placement.col + dirs[dir][0], row: last.placement.row + dirs[dir][1], layer: 1, rotation: dropMode.rotation };
            if (!inside(drop) || entities.some(e => cell(e) === cell(drop))) return;
            const all = [...entities, drop], dropNode = placed(drop, dropMode), lowerOptions = lowNodes(entities), upperWalk = [...upper, dropNode];
            function visit(path, used, functional = all) {
                if (count.lowerExpanded >= count.maxLowerExpanded || path.length > 7) return;
                count.lowerExpanded++;
                if (path.length >= 2) admit(functional, upperWalk, path, config);
                const prior = path.at(-1) ?? dropNode;
                for (const n of lowerOptions) if (!used.has(n.physicalChannelId) && measuredPortConnection(prior, n).ok) {
                    visit([...path, n], new Set([...used, n.physicalChannelId]), functional);
                }
                // One NEW, lower-only connector may precede reused holes. It is a
                // real registered channel/entity, not an invented edge or motion.
                if (!path.length && all.length + 2 <= 16) for (const modelName of ['9.glb', '10.glb']) for (const rotation of rotations) {
                    for (const m of registry.lower.get(modelName + ':' + rotation)) {
                        const p = m.geometryPorts.input.point, xyz = [prior.output.x - .5 - p.x, prior.output.z - .5 - p.z, prior.output.y - p.y];
                        if (xyz.some(v => Math.abs(v - Math.round(v)) > 1e-7)) continue;
                        const [col, row, layer] = xyz.map(Math.round), e = { instanceId: 'lower-connector', modelName, col, row, layer, rotation };
                        if (!inside(e) || layer !== 1 || all.some(a => cell(a) === cell(e))) continue;
                        const n = placed(e, m);
                        if (measuredPortConnection(prior, n).ok) visit([n], new Set([...used, n.physicalChannelId]), [...all, e]);
                    }
                }
            }
            visit([], new Set(upperWalk.map(n => n.physicalChannelId)));
        }
        function explore(entities, upper, turns) {
            if (count.upperExpanded >= count.maxUpperExpanded || pool.size - count.poolBefore >= 24) return;
            count.upperExpanded++;
            if (entities.length >= 6 && turns >= 4) close(entities, upper);
            if (entities.length >= 14 || turns > 8 || count.lowerExpanded >= count.maxLowerExpanded) return;
            const last = upper.at(-1), incoming = last.mode.outputDir, col = last.placement.col + dirs[incoming][0], row = last.placement.row + dirs[incoming][1];
            if (!inside({ col, row }) || entities.some(e => e.col === col && e.row === row)) return;
            const choices = [0, 1, 3].sort((a, b) => cmp(hash([COUNTERFLOW_SEED, startModel, turnModel, entities.map(cell), a]), hash([COUNTERFLOW_SEED, startModel, turnModel, entities.map(cell), b])));
            for (const delta of choices) {
                const outgoing = (incoming + delta) % 4, modelName = delta ? turnModel : '4.glb', m = registry.top(modelName, incoming, outgoing);
                const entity = { instanceId: 'e' + entities.length, modelName, col, row, layer: 1, rotation: m.rotation };
                explore([...entities, entity], [...upper, placed(entity, m)], turns + Number(delta !== 0));
            }
        }
        explore([first], [placed(first, firstMode)], 0); counters.push({ ...count, acceptedPool: pool.size - count.poolBefore });
    }
    const ordered = [...pool.values()].sort((a, b) => cmp(hash([COUNTERFLOW_SEED, a.signature]), hash([COUNTERFLOW_SEED, b.signature])));
    const selected = ordered.filter(r => r.candidate.graph.entities[0].modelName === '9.glb').slice(0, 6);
    // A reflected GLB is NOT assumed interchangeable. Solve a registered rotation
    // satisfying EVERY selected top/lower port direction for the replacement GLB.
    // Mirror children retain parent ancestry and stay in the SAME heldout family.
    const mirrorDirection = d => (2 - d + 4) % 4;
    for (const row of [...selected]) {
        const c = row.candidate, originalNodes = c.walk.map(id => c.graph.nodes.find(n => n.channelId === id));
        const replacements = { '7.glb': '8.glb', '8.glb': '7.glb', '9.glb': '10.glb', '10.glb': '9.glb' };
        const functional = c.graph.entities.filter(e => !['1.glb', 'MK.glb'].includes(e.modelName)).map(e => {
            const modelName = replacements[e.modelName] ?? e.modelName, visits = originalNodes.filter(n => n.instanceId === e.instanceId);
            const rotation = rotations.find(angle => visits.every(n => {
                const options = n.mode.entryLane === 'top' ? supportedChannelModes({ modelName, rotation: angle }).filter(m => m.entryLane === 'top')
                    : registry.lower.get(modelName + ':' + angle);
                return options.some(m => m.entryLane === n.mode.entryLane && m.inputTravelDir === mirrorDirection(n.mode.inputTravelDir) && m.outputDir === mirrorDirection(n.mode.outputDir));
            }));
            if (rotation === undefined) throw Error('P35-mirror-has-no-registered-channel-rotation');
            return { ...e, modelName, col: 10 - e.col, rotation };
        });
        const mirrored = originalNodes.map(n => {
            const e = functional.find(e => e.instanceId === n.instanceId), options = n.mode.entryLane === 'top'
                ? supportedChannelModes({ modelName: e.modelName, rotation: e.rotation }).filter(m => m.entryLane === 'top') : registry.lower.get(e.modelName + ':' + e.rotation);
            return placed(e, options.find(m => m.entryLane === n.mode.entryLane && m.inputTravelDir === mirrorDirection(n.mode.inputTravelDir) && m.outputDir === mirrorDirection(n.mode.outputDir)));
        });
        const boundary = mirrored.findIndex(n => n.mode.entryLane !== 'top'), priorKeys = new Set(pool.keys());
        admit(functional, mirrored.slice(0, boundary), mirrored.slice(boundary), { startModel: '10.glb', mirroredParentCandidateId: c.candidateId }, c);
        const child = [...pool].find(([key]) => !priorKeys.has(key))?.[1];
        if (!child) throw Error('P35-mirror-failed-original-geometry-release-or-novelty-gates'); selected.push(child);
    }
    const candidates = selected.map((row, runIndex) => ({ ...row, runIndex }));
    return { version: COUNTERFLOW_VERSION, seed: COUNTERFLOW_SEED, enumeration: counters, poolSize: pool.size, rejected, candidates,
        expectedSelection: 12, geometryComplete: candidates.length === 12, selectionUsesPhysicalLabels: false,
        mechanismPreviouslyObserved: false, newPhysicalRuns: 0, gnnInvoked: false, formalTrainingEligible: false };
}
export function validateCounterflowCandidate(row, args) {
    const c = row.candidate, { candidateId, version, ...body } = c;
    if (version !== COUNTERFLOW_VERSION || candidateId !== 'p35-' + hash(body).slice(0, 20)) throw Error('P35-candidate-id-or-body-changed');
    if (JSON.stringify(c.graph.inventory) !== JSON.stringify(STOCK) || JSON.stringify(c.graph.workspace) !== JSON.stringify({ cols: 11, rows: 11, layers: 2 })) throw Error('P35-task-stock-or-space-changed');
    const entities = c.graph.entities.map(({ instanceId, modelName, col, row, layer, rotation }) => ({ instanceId, modelName, col, row, layer, rotation }));
    const rebuilt = buildNonuniformPhysicalGraph({ entities, inventory: STOCK, workspace: c.graph.workspace }, args.evidence);
    if (JSON.stringify(rebuilt) !== JSON.stringify(c.graph)) throw Error('P35-original-registry-graph-rebuild');
    const contract = createGeneralObserverContract(c, args.basinEvidence), witnesses = counterflowWitnesses(c), first = contract.nodes[0];
    if (first.instanceId !== 'start' || !['9.glb', '10.glb'].includes(first.modelName) || first.mode.entryLane !== 'top'
        || first.mode.inputTravelDir !== 1 || first.placement.rotation !== 0 || c.walk.some(id => id.includes('p26-reverse'))
        || !witnesses.some(w => w.instanceId === 'start' && !w.samePhysicalHole) || contract.plannedReusedEntities.length < 2) throw Error('P35-counterflow-mechanism-not-witnessed');
    const taskInput = { inventory: c.graph.inventory, workspace: c.graph.workspace, startModel: first.modelName, startMode: first.modeId,
        initialization: 'frozen-baseline-above-GLB-bounds' }, taskFamilyId = 'p27-task-' + hash(taskInput).slice(0, 16);
    if (c.taskFamilyId !== taskFamilyId || c.taskId !== taskFamilyId + '-development' || c.routeFamilyId !== COUNTERFLOW_FAMILY
        || c.routeLineageId !== COUNTERFLOW_FAMILY + '-lineage') throw Error('P35-family-or-task-forgery');
    const release = auditPhysicalRelease(c, args.root), functional = entities.filter(e => e.modelName !== '1.glb');
    if (row.signature !== physicalLayoutSignature(c) || JSON.stringify(row.release) !== JSON.stringify(release) || release.status !== 'reference-clearance-compatible'
        || JSON.stringify(row.witnesses) !== JSON.stringify(witnesses) || row.geometryAudit.functionalEntities !== functional.length
        || row.geometryAudit.supportEntities !== entities.length - functional.length || row.geometryAudit.visitsIncludingMK !== c.walk.length + 1
        || JSON.stringify(row.geometryAudit.plannedReusedEntities) !== JSON.stringify(contract.plannedReusedEntities)
        || row.geometryAudit.physicsVerified !== false || row.geometryAudit.actualVisitedBaseLayers !== null
        || row.runStatus !== 'not-run' || row.captureLabel !== null || row.labelMask !== false
        || c.trainingEligible !== false || c.formalTrainingEligible !== false) throw Error('P35-false-evidence-or-label');
    return true;
}
