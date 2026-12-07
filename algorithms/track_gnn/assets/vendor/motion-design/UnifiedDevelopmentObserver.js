// P40: one NEW label contract. Never rewrite old observers, labels or physics.
import { GENERAL_PHYSICS, createGeneralObserverContract, initialGeneralState, validateGeneralSample, summarizeGeneralObservation } from './GeneralOrderedBasinObserver.js';
import { createIntermediateContract } from './IntermediateFlightObserver.js';
import { createReuseLandingContract, LOWER_LANDING_INTERFACE } from './ReuseThenLandingObserver.js';
import { crossedChannelExit } from './PhysicalChannelPlanning.js';
import { closedReuseEnvelope } from './ClosedPhysicalReuseSearch.js';
import { mkBasinObservation } from './MkBasinCapture.js';

export const UNIFIED_OBSERVER_VERSION = 'unified-ordered-development-observer-p40-v1';
export const UNIFIED_LABEL_VERSION = 'ordered-registered-transfers-first-MK-active-scope-60s-p40-v1';
const requireValid = (v, why) => { if (!v) throw Error('P40-observer: ' + why); };
const inside = (p, r) => p.x >= r.minX && p.x <= r.maxX && p.y >= r.minY && p.y <= r.maxY && p.z >= r.minZ && p.z <= r.maxZ;

export function createUnifiedContract(candidate, basinEvidence, physics = GENERAL_PHYSICS) {
    requireValid(JSON.stringify(physics) === JSON.stringify(GENERAL_PHYSICS), 'physics-override');
    const transfers = candidate.intermediateTransfers ?? [];
    requireValid(Array.isArray(transfers) && transfers.length <= 1, 'unsupported-intermediate-count');
    // Old creators are used ONLY as frozen geometry/interface validators. Runtime
    // ordering, motion scope and accumulation below share this single new version.
    const kind = !transfers.length ? 'ordered-contact-and-terminal'
        : transfers[0].interfaceVersion === LOWER_LANDING_INTERFACE ? 'reuse-then-lower-landing' : 'registered-drop-to-receiver';
    const base = !transfers.length ? createGeneralObserverContract(candidate, basinEvidence, physics)
        : kind === 'reuse-then-lower-landing' ? createReuseLandingContract(candidate, basinEvidence, physics)
            : createIntermediateContract(candidate, basinEvidence, physics);
    const contract = { ...base, version: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        interfaceKind: kind, intermediate: base.intermediate ?? null };
    contract.semanticInput = {
        version: 'unified-observer-static-input-p40-v1', candidateId: candidate.candidateId,
        orderedVisits: base.nodes.map((n, i) => ({ index: i, instanceId: n.instanceId, physicalChannelId: n.physicalChannelId,
            modelName: n.modelName, modeId: n.modeId, input: n.input, output: n.output, baseLayer: n.placement.layer })),
        targetMK: { instanceId: base.end.instanceId, placement: base.end.placement, input: base.end.input },
        transitions: base.nodes.slice(1).map((n, i) => ({ fromIndex: i, toIndex: i + 1,
            type: base.intermediate?.index === i ? 'registered-passive-flight' : 'measured-port-contact',
            requireAirborneThenReceiverContact: base.intermediate?.index === i,
            hardConstraintPassed: base.intermediate?.index === i ? null : true,
            flightRegion: base.intermediate?.index === i ? base.intermediate.region : null })),
        terminalTransfer: { type: base.transferType, requireAirborne: base.transferType === 'passive-flight', region: base.terminalRegion },
        basinEvidence, physics, sameHoleReuseAllowed: false, firstQualifiedBasinCapture: true,
        tensorConversionImplemented: false, noOutcomeDerivedInputs: true
    };
    return contract;
}

export function initialUnifiedState(contract) {
    return { ...initialGeneralState(contract), intermediateTransfer: contract.intermediate ? {
        from: contract.intermediate.from.channelId, to: contract.intermediate.to.channelId,
        releasedStep: null, airborneStep: null, landedStep: null, landingEvidence: null } : null };
}

export function unifiedMotionScope(p, state, contract) {
    if (state.captured || state.failureType) return false;
    if (state.phase === 'intermediate-flight') return inside(p, contract.intermediate.region);
    return state.released ? inside(p, contract.terminalRegion) : closedReuseEnvelope(p, contract.nodes[state.index], contract.physics);
}

export function advanceUnifiedState(state, previous, p, step, c) {
    requireValid(!state.captured && !state.failureType, 'sample-after-terminal-event');
    validateGeneralSample(p, previous, step, c);
    if (!state.released) for (let i = state.index + 1; i < c.nodes.length; i++) {
        const n = c.nodes[i];
        if (p.contacts.includes(n.instanceId) && closedReuseEnvelope(p, n, c.physics)) state.futureContacts[i] = true;
        if (state.futureContacts[i] && crossedChannelExit(previous, p, n, c.physics)) {
            state.failureType = 'wrong-order'; state.failureSequenceIndex = i; state.phase = 'failed'; return state;
        }
    }
    const transfer = state.intermediateTransfer;
    if (state.phase === 'intermediate-flight') {
        if (!p.contacts.length && transfer.airborneStep === null) { transfer.airborneStep = step; state.airborneObserved = true; }
        const receiver = c.intermediate.to;
        if (transfer.airborneStep !== null && p.contacts.includes(receiver.instanceId) && closedReuseEnvelope(p, receiver, c.physics)) {
            transfer.landedStep = step; transfer.landingEvidence = { step, time: p.time,
                position: { x: p.x, y: p.y, z: p.z }, receiverChannelId: receiver.channelId, contacts: [...p.contacts] };
            state.phase = 'ordered-contact'; state.visits[state.index].contactStep = step;
        }
    }
    if (!state.released && state.phase === 'ordered-contact') {
        const n = c.nodes[state.index], visit = state.visits[state.index];
        if (visit.contactStep === null && p.contacts.includes(n.instanceId) && closedReuseEnvelope(p, n, c.physics)) visit.contactStep = step;
        if (visit.contactStep !== null && crossedChannelExit(previous, p, n, c.physics)) {
            visit.exitStep = step;
            const byEntity = new Map();
            for (const v of state.visits.filter(v => v.exitStep !== null)) {
                if (!byEntity.has(v.instanceId)) byEntity.set(v.instanceId, new Set());
                byEntity.get(v.instanceId).add(v.physicalChannelId);
            }
            state.actualReusedEntities = [...byEntity].filter(([, s]) => s.size > 1).map(([id]) => id);
            if (c.intermediate && state.index === c.intermediate.index) {
                transfer.releasedStep = step; state.index++; state.phase = 'intermediate-flight';
                if (!p.contacts.length) { transfer.airborneStep = step; state.airborneObserved = true; }
            } else if (state.index === c.nodes.length - 1) {
                state.released = true; state.phase = 'terminal-' + c.transferType;
            } else state.index++;
        }
    }
    if (state.released && !p.contacts.length) state.airborneObserved = true;
    if (p.contacts.includes(c.end.instanceId)) {
        const allExits = state.visits.every(v => v.exitStep !== null);
        const transferComplete = !transfer || transfer.releasedStep !== null && transfer.airborneStep !== null && transfer.landedStep !== null;
        const eligible = allExits && transferComplete && (c.transferType !== 'passive-flight' || state.airborneObserved);
        const o = mkBasinObservation(p, p.contacts, c.end.placement, c.basinEvidence, { eligible });
        if (o.captured) { state.captured = true; state.phase = 'captured'; state.captureEvidence = { step, time: p.time, position: p, observation: o }; }
        else if ((!allExits || !transferComplete) && o.rawMKContact && o.withinCaptureRadius && o.withinHeightBand && o.nearMeasuredFloor && o.sphereInsideBasin) {
            state.failureType = 'wrong-order'; state.failureSequenceIndex = c.nodes.length; state.phase = 'failed';
        }
    }
    return state;
}

export function summarizeUnified(state, trajectory, termination, effectiveTime, length, contract) {
    const result = summarizeGeneralObservation(state, trajectory, termination, effectiveTime, length, contract);
    const t = state.intermediateTransfer;
    requireValid(!state.captured || !t || t.releasedStep !== null && t.airborneStep !== null && t.landedStep !== null, 'capture-without-transfer');
    return { ...result, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
        motionTimeDefinition: 'right-endpoint-dt; speed>frozen-threshold; current-declared-channel-or-registered-flight-or-terminal-scope; before-first-stop',
        interfaceKind: contract.interfaceKind, intermediateTransfer: t, developmentOnly: true,
        oldLabelRewritten: false, tensorConversionImplemented: false };
}

export function replayUnified(trajectory, candidate, basinEvidence, termination, physics = GENERAL_PHYSICS) {
    const c = createUnifiedContract(candidate, basinEvidence, physics), state = initialUnifiedState(c);
    requireValid(Array.isArray(trajectory) && trajectory.length >= 2, 'missing-trajectory');
    validateGeneralSample(trajectory[0], null, 0, c);
    let effective = 0, length = 0;
    for (let step = 1; step < trajectory.length; step++) {
        const p = trajectory[step], prior = trajectory[step - 1]; validateGeneralSample(p, prior, step, c);
        if (p.speed > physics.speedThreshold && unifiedMotionScope(p, state, c)) effective += p.time - prior.time;
        length += Math.hypot(p.x - prior.x, p.y - prior.y, p.z - prior.z); advanceUnifiedState(state, prior, p, step, c);
    }
    return summarizeUnified(state, trajectory, termination, effective, length, c);
}
