// P47 protocol/facts guards only. These functions do NOT validate GLB geometry,
// instantiate a physics world, generate candidates, assign final data roles, or train.
import { createHash } from 'node:crypto';
import { GENERAL_PHYSICS } from '../../assets/vendor/motion-design/GeneralOrderedBasinObserver.js';
import { UNIFIED_LABEL_VERSION, UNIFIED_OBSERVER_VERSION } from '../../assets/vendor/motion-design/UnifiedDevelopmentObserver.js';

export const VERSION = 'matched-inventory-time-data-protocol-p47-v1';
export const SEED = 20261023;
export const ROLES = Object.freeze(['train-new', 'validation-new', 'test-sealed-new']);
export const MECHANISMS = Object.freeze(['straight-fed-curved-return', 'registered-drop-to-ground-receiver', 'reuse-before-lower-ground-receiver']);
const need = (ok, reason) => { if (!ok) throw Error('P47-' + reason); };
export function finite(value) {
    if (typeof value === 'number') need(Number.isFinite(value), 'nonfinite');
    else if (value && typeof value === 'object') for (const v of Object.values(value)) finite(v);
}
export function stable(value) {
    finite(value);
    if (Array.isArray(value)) return '[' + value.map(stable).join(',') + ']';
    if (value && typeof value === 'object') return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + stable(value[k])).join(',') + '}';
    need(value !== undefined, 'undefined-value');
    return JSON.stringify(value);
}
export const fingerprint = value => createHash('sha256').update(stable(value)).digest('hex');

// Deliberately conservative: ignore models, straight lengths, translation, whole
// path reversal, reflection and cyclic turn origin. This can merge unrelated open
// routes. Insufficient components must block acquisition, not weaken grouping.
export function canonicalTurns(word) {
    need(typeof word === 'string' && /^[LRU]*$/.test(word), 'invalid-turn-word');
    const mirror = s => [...s].map(c => c === 'L' ? 'R' : c === 'R' ? 'L' : 'U').join('');
    const forms = [word, mirror(word), [...word].reverse().join(''), mirror([...word].reverse().join(''))];
    return forms.flatMap(s => s.length ? Array.from({ length: s.length }, (_, i) => s.slice(i) + s.slice(0, i)) : ['']).sort()[0];
}
export function turnWord(nodes) {
    return nodes.filter(n => !n.terminal).map(n => {
        const from = n.mode?.inputTravelDir ?? n.inputDir, to = n.mode?.outputDir ?? n.outputDir;
        need([from, to].every(v => Number.isInteger(v) && v >= 0 && v < 4), 'unregistered-direction');
        return ['', 'R', 'U', 'L'][(to - from + 4) % 4];
    }).join('');
}
export function normalizedInventory(inventory) {
    need(inventory && typeof inventory === 'object' && !Array.isArray(inventory), 'inventory-fields');
    const stock = {};
    for (let i = 1; i <= 12; i++) stock[i + '.glb'] = inventory[i + '.glb'] ?? 0;
    stock['MK.glb'] = inventory['MK.glb'] ?? 0;
    need(Object.values(stock).every(v => Number.isSafeInteger(v) && v >= 0), 'inventory-count');
    need(Object.keys(inventory).every(k => k in stock), 'unknown-inventory-model');
    return stock;
}
export function resourceFingerprint({ inventory, workspace, startModel, startMode }) {
    need(inventory && workspace && startModel && startMode, 'resource-fields');
    const stock = normalizedInventory(inventory);
    return fingerprint({ inventory: stock, workspace, startModel, startMode, initialization: 'frozen-baseline-above-GLB-bounds' });
}
export function layoutFingerprint(candidate) {
    const entities = candidate.graph.entities, byId = new Map(entities.map(e => [e.instanceId, e]));
    need(byId.size === entities.length, 'duplicate-entity');
    const pose = e => [e.modelName, e.col, e.row, e.layer, ((Math.round(e.rotation / (Math.PI / 2)) % 4) + 4) % 4];
    const point = p => p == null ? null : ['x','y','z'].map(k => { need(typeof p[k] === 'number' && Number.isFinite(p[k]), 'layout-port'); return Number(p[k].toFixed(8)); });
    const visits = [...candidate.walk, candidate.endChannelId].map(id => {
        const n = candidate.graph.nodes.find(node => node.channelId === id); need(n && byId.has(n.instanceId), 'layout-channel');
        return { pose: pose(byId.get(n.instanceId)), input: point(n.input), output: point(n.output) };
    });
    return fingerprint({ placements: entities.map(pose).sort((a, b) => stable(a) < stable(b) ? -1 : stable(a) > stable(b) ? 1 : 0), visits });
}

export function buildProtocol() {
    return {
        version: VERSION, rootSeed: SEED, status: 'protocol-frozen-candidates-not-generated',
        objective: 'maximize observed successful effective motion time within fixed inventory/workspace/initial state and frozen physics',
        developmentOnly: true, formalTrainingEligible: false,
        scope: { placementLayers: 2, functionalEntitiesIncludingMK: [6, 16], maximumVisitsIncludingMK: 32,
            supportCountsInventoryButNotFunctionalLength: true, entityInventoryCountedOnce: true,
            sameEntityDifferentHoleAllowed: true, repeatedSamePhysicalHoleForbidden: true,
            modelCoverage: 'only existing frozen registered static channel modes; 11.glb static-drop mode only, no launch/active capability' },
        targetsNotActualCounts: { candidates: 144, structuralComponents: 36, candidatesPerInventoryTask: 4,
            componentsByRole: { 'train-new': 18, 'validation-new': 9, 'test-sealed-new': 9 },
            candidatesByRole: { 'train-new': 72, 'validation-new': 36, 'test-sealed-new': 36 },
            primaryMechanismComponentsByRole: { 'train-new': 6, 'validation-new': 3, 'test-sealed-new': 3 },
            mechanismNames: [...MECHANISMS], feasibleGeometryDemonstrated: false },
        grouping: { algorithm: 'transitive-union-of-computed-resource-coarse-turn-shape-and-declared-task-family-route-family-lineage-root-parent',
            shape: 'all nonterminal turn symbols L/R/U; canonical cyclic shifts, reflection and reversal; ignore models and straight-run lengths',
            sameContextHashIncludes: ['inventory','workspace','initialPosition','initialVelocity','startModelModeAndPorts','physics','basinRule','objective'],
            allVariantsParentsMirrorsTailsAndModelSubstitutionsStayTogether: true,
            newHoldoutComponentsMustHaveNoHistoricalAlias: true,
            historicalKnowledgeTrainOnly: true, statisticalIndependenceProven: false,
            resourceIdentityMayNotContainRoleOrSeedSalt: true },
        reservation: { state: 'not-created-no-real-candidate-assignments', beforeAnyPhysicalLabel: true,
            order: 'geometry preflight -> conservative components -> capacity audit -> hash-ranked whole-component reservation -> immutable manifest -> smoke',
            rankingHash: 'SHA256 of rootSeed plus sorted component aliases; no labels or model scores',
            stratifyByPrimaryMechanism: true, mixedMechanismPrimaryRule: 'first present mechanism in fixed mechanismNames order',
            holdoutAllocation: 'novel test components first, novel validation second, remaining train; per-mechanism quotas; historical aliases forbid holdout',
            insufficientCapacity: 'stop with deficit report; no relabeling, split salt, duplicated/mirrored roots, or relaxed geometry',
            noOldRoleReassignment: true, oldValidationHistoricalDiagnosisOnly: true,
            allLegacySealedRecordsExcludedFromNewGenerationTrainingSelection: true },
        matchedTasks: { candidatesPerTask: 4, distinctLayoutsRequired: true, sameStrictTaskContext: true,
            atLeastOneHardPairPerTask: true, hardPair: {
                exactFields: ['functionalEntities','orderedVisits','usedInventory','supportEntities','plannedReusedEntities','globalStaticFingerprint'],
                maxPortChordDifferenceCells: .05, minDistinctTurnLayoutOrChannelOrder: true,
                globalFingerprintMeaning: 'source fields of P44 global inputs only; future tensor conversion must verify raw-global-vector parity',
                trajectoryOrObservedTimeMayNotEnterMatching: true },
            interventions: ['layout/turn order','upper-lower channel visitation order','entity reuse placement','descent position'],
            noClaimInterventionsAlreadyFeasible: true, withinTaskPairsNotIndependentSamples: true },
        physics: { parameters: GENERAL_PHYSICS, observerVersion: UNIFIED_OBSERVER_VERSION, labelVersion: UNIFIED_LABEL_VERSION,
            success: 'all declared ordered visits/transfers then first qualified MK basin within60s; no residence requirement',
            effectiveTime: 'right-endpoint dt at speed>frozen threshold in active declared channel/registered flight/terminal scope before first terminal event',
            initialSpeedCells: .7, uniformFriction: .2, observationSeconds: 60,
            geometryAndReleaseAuditRequiredBeforeWorldCreation: true, realityCalibrated: false,
            noParameterSearchOrManualSeamLoss: true, noGuidanceOrVelocityReset: true },
        labels: { notRunAndExecutionError: 'all task masks false; not physical negatives',
            completedPhysicalFailure: 'capture=0; successful-time mask false; observed time/length retained, timeout censored',
            captured: 'capture=1; successful-time and observed-time masks true',
            noFabricatedFailureQuota: true, noOutcomeBasedReplacementOrDiscard: true,
            scoreMayNotReplaceOriginalLabels: true, pairLabel: 'only two completed captured candidates in one fixed task; sign of true effective-time difference',
            truthTieToleranceSeconds: 1e-8, meaningfulTimeGapSeconds: .5,
            smallGapPairsRetainedAndReported: true, allRawLabelsFullTrajectoriesAndFailuresPreserved: true },
        trainingReadiness: { notAuthorizedThisStage: true, fitTransformsOnTrainOnly: true,
            timeRegressionRequiresValidCapturedTrainSamples: true, classificationRequiresBothClassesInTrain: true,
            failureToObtainNegativesDoesNotAuthorizeParameterChangesOrFabrication: true,
            allSuccessCohortMayOnlySupportConditionalTimeRegression: true,
            potentialPairwiseLossIsUnprovenNotEnabled: true, noOldModelOrWebReplacement: true },
        evaluation: { primary: ['within-task hard-pair concordance with ties','Top-1 successful time and physical failure rate',
            'regret against best observed successful candidate','macro average over task/components'],
            taskWithNoObservedSuccess: 'report separately; conditional regret undefined, never drop silently',
            supplementary: ['MAE/RMSE/Pearson/Spearman','same-count/same-global subset','mechanism/length/reuse/turn strata'],
            baselines: ['mean/count/geometry','global MLP','no-edge GNN','edge GNN','ordinary search at matched budget'],
            onlyDevelopmentValidationSelectsCheckpoints: true, predeclareModelsSeedsBudgetsAndLossesBeforeNextTraining: true,
            testLabels: 'sealed at collection; no model metrics/labels to training or selection; one final frozen-model opening recorded immutably',
            geometryKnownToPrelabelSplitterNotOutcomeLeakage: true, Top3WithFourCandidatesNotAutomaticallyTrivial: true,
            noGlobalOptimalityOrPaperFinalClaim: true },
        runPlan: { authorizedNow: { candidatesGenerated: 0, physicalTrials: 0, trainingRuns: 0, modelTestOpenings: 0 },
            nextGate: 'geometry-only feasibility; real 4-route matched pools and conservative novel component capacity',
            proposedSmoke: { routes: 12, role: 'train-new only', coverage: 'four per primary mechanism across distinct components',
                beforeBulk: ['immutable candidate/role manifest','real GLB/release audit','physics/context hash','observer/replay equality'],
                countIsTargetNotExecuted: true },
            remainingPhysicalTrialsIfAll144Accepted: 132, oneRunPerCandidate: true,
            retryOnlyExecutionErrorsWithExactCandidateAndContext: true,
            contextMismatch: 'refuse reuse; preserve original record and reason',
            futureBulkRunNeedsSeparateExplicitStage: true },
    };
}

export function validateProtocol(p) {
    need(stable(p) === stable(buildProtocol()), 'protocol-drift');
    const t = p.targetsNotActualCounts;
    need(Object.values(t.candidatesByRole).reduce((a, b) => a + b) === t.candidates && t.structuralComponents * t.candidatesPerInventoryTask === t.candidates, 'target-arithmetic');
    for (const role of ROLES) need(t.componentsByRole[role] * 4 === t.candidatesByRole[role]
        && t.primaryMechanismComponentsByRole[role] * MECHANISMS.length === t.componentsByRole[role], 'stratum-arithmetic');
    return true;
}

// Facts schema is deliberately not a GLB certificate. A future adapter must
// derive these from validated frozen geometry and verify global tensor parity.
export function validateFacts(f) {
    finite(f);
    for (const key of ['candidateId','taskFamilyId','routeFamilyId','routeLineageId','structuralRootId','poolId',
        'taskContextHash','resourceHash','layoutHash','globalStaticFingerprint']) need(typeof f[key] === 'string' && f[key].length > 0, 'facts-field:' + key);
    need(MECHANISMS.includes(f.mechanism), 'facts-mechanism'); canonicalTurns(f.turnWord);
    need(Number.isInteger(f.functionalEntities) && f.functionalEntities >= 6 && f.functionalEntities <= 16
        && Number.isInteger(f.orderedVisits) && f.orderedVisits >= f.functionalEntities && f.orderedVisits <= 32, 'facts-scope');
    need(Number.isInteger(f.supportEntities) && f.supportEntities >= 0 && Number.isInteger(f.plannedReusedEntities) && f.plannedReusedEntities >= 0, 'facts-count');
    need(typeof f.portChordProxyCells === 'number' && f.portChordProxyCells > 0 && f.usedInventory && typeof f.usedInventory === 'object', 'facts-features');
    need(Object.values(f.usedInventory).every(v => Number.isInteger(v) && v >= 0), 'facts-used-inventory');
    const used = normalizedInventory(f.usedInventory);
    need(used['MK.glb'] === 1 && used['1.glb'] === f.supportEntities
        && Object.entries(used).filter(([m]) => m !== '1.glb').reduce((s, [, n]) => s + n, 0) === f.functionalEntities, 'facts-entity-inventory-count');
    need(f.runStatus === 'not-run' && f.captureLabel === null && f.labelMask === false && f.formalTrainingEligible === false, 'facts-not-prelabel');
    need(f.parentCandidateId === null || typeof f.parentCandidateId === 'string' && f.parentCandidateId.length > 0, 'facts-parent');
    return true;
}

export function factAliases(f) {
    validateFacts(f);
    return ['resource:' + f.resourceHash, 'shape:' + canonicalTurns(f.turnWord),
        ...['taskFamilyId','routeFamilyId','routeLineageId','structuralRootId'].map(k => k + ':' + f[k])];
}
export function componentsFor(facts) {
    const byId = new Map(), parent = new Map(), owners = new Map();
    for (const f of facts) { validateFacts(f); need(!byId.has(f.candidateId), 'duplicate-candidate'); byId.set(f.candidateId, f); parent.set(f.candidateId, f.candidateId); }
    const find = id => { const next = parent.get(id); if (next === id) return id; const result = find(next); parent.set(id, result); return result; };
    const union = (a, b) => { a = find(a); b = find(b); if (a !== b) parent.set(a > b ? a : b, a > b ? b : a); };
    for (const f of facts) {
        for (const alias of factAliases(f)) { if (owners.has(alias)) union(f.candidateId, owners.get(alias)); else owners.set(alias, f.candidateId); }
        if (f.parentCandidateId) { need(byId.has(f.parentCandidateId), 'missing-parent-no-independent-child'); union(f.candidateId, f.parentCandidateId); }
    }
    const grouped = new Map();
    for (const f of facts) { const k = find(f.candidateId); if (!grouped.has(k)) grouped.set(k, []); grouped.get(k).push(f); }
    return [...grouped.values()].map(rows => {
        rows.sort((a, b) => a.candidateId < b.candidateId ? -1 : a.candidateId > b.candidateId ? 1 : 0);
        const aliases = [...new Set(rows.flatMap(factAliases))].sort();
        return { componentId: fingerprint(aliases), rankHash: fingerprint({ rootSeed: SEED, aliases }), aliases,
            candidateIds: rows.map(f => f.candidateId),
            primaryMechanism: MECHANISMS.find(m => rows.some(f => f.mechanism === m)) };
    }).sort((a, b) => a.rankHash < b.rankHash ? -1 : a.rankHash > b.rankHash ? 1 : 0);
}

export function hardPairs(pool) {
    for (const f of pool) validateFacts(f);
    const pairs = [];
    for (let i = 0; i < pool.length; i++) for (let j = i + 1; j < pool.length; j++) {
        const a = pool[i], b = pool[j];
        const match = ['poolId','taskContextHash','resourceHash','functionalEntities','orderedVisits','supportEntities','plannedReusedEntities','globalStaticFingerprint']
            .every(k => a[k] === b[k]) && stable(normalizedInventory(a.usedInventory)) === stable(normalizedInventory(b.usedInventory))
            && a.layoutHash !== b.layoutHash && Math.abs(a.portChordProxyCells - b.portChordProxyCells) <= .05 + 1e-12;
        if (match) pairs.push([a.candidateId, b.candidateId].sort());
    }
    return pairs.sort((a, b) => stable(a) < stable(b) ? -1 : stable(a) > stable(b) ? 1 : 0);
}

export function auditReservation(facts, assignments, historicalAliases = []) {
    need(facts.length > 0, 'empty-reservation');
    const components = componentsFor(facts), history = new Set(historicalAliases), byId = new Map(facts.map(f => [f.candidateId, f]));
    need(Object.keys(assignments).length === facts.length && Object.keys(assignments).every(id => byId.has(id)), 'assignment-correspondence');
    const pools = new Map();
    for (const f of facts) {
        need(ROLES.includes(assignments[f.candidateId]), 'invalid-role');
        need(!history.has('layout:' + f.layoutHash), 'historical-layout-duplicate');
        if (!pools.has(f.poolId)) pools.set(f.poolId, []); pools.get(f.poolId).push(f);
    }
    for (const c of components) {
        const roles = new Set(c.candidateIds.map(id => assignments[id])); need(roles.size === 1, 'component-leakage');
        need([...roles][0] === 'train-new' || !c.aliases.some(a => history.has(a)), 'historical-holdout-overlap');
    }
    let matchedPools = 0;
    for (const pool of pools.values()) {
        need(pool.length === 4 && new Set(pool.map(f => f.layoutHash)).size === 4, 'four-distinct-layouts-required');
        need(new Set(pool.map(f => f.taskContextHash)).size === 1 && new Set(pool.map(f => f.resourceHash)).size === 1, 'pool-context-mismatch');
        need(new Set(pool.map(f => assignments[f.candidateId])).size === 1, 'pool-role-leakage');
        need(hardPairs(pool).length > 0, 'missing-hard-pair'); matchedPools++;
    }
    const actualCounts = Object.fromEntries(ROLES.map(role => [role, facts.filter(f => assignments[f.candidateId] === role).length]));
    const componentCounts = Object.fromEntries(ROLES.map(role => [role, components.filter(c => assignments[c.candidateIds[0]] === role).length]));
    const stratumCounts = Object.fromEntries(ROLES.map(role => [role, Object.fromEntries(MECHANISMS.map(m => [m,
        components.filter(c => assignments[c.candidateIds[0]] === role && c.primaryMechanism === m).length]))]));
    const target = buildProtocol().targetsNotActualCounts;
    const targetCountsMet = stable(actualCounts) === stable(target.candidatesByRole) && stable(componentCounts) === stable(target.componentsByRole)
        && ROLES.every(role => MECHANISMS.every(m => stratumCounts[role][m] === target.primaryMechanismComponentsByRole[role]));
    return { candidateCount: facts.length, componentCount: components.length, matchedPools, actualCounts, componentCounts, stratumCounts,
        targetCountsMet, prelabelMetadataAuditPassed: true, rolesAreCandidateSpecificNotSlots: true,
        geometryEvidenceVerified: false, releaseAuditVerified: false, globalTensorParityVerified: false,
        physicalRunsAuthorized: 0, readyForPhysics: false, formalTrainingEligible: false };
}

export function labelMasks({ runStatus, captured = null, termination = null }) {
    need(['not-run','execution-error','completed'].includes(runStatus), 'invalid-run-status');
    if (runStatus !== 'completed') { need(captured === null && termination === null, 'nonphysical-status-has-capture-or-termination'); return { capture: false, successfulTime: false, observedTime: false, observedTimeCensored: false }; }
    need(typeof captured === 'boolean' && typeof termination === 'string' && (captured === (termination === 'captured')), 'completed-label-inconsistent');
    need(['captured','wrong-order','timeout','fell-out','stalled','missed-capture','out-of-bounds'].includes(termination), 'unknown-physical-termination');
    return { capture: true, successfulTime: captured, observedTime: true, observedTimeCensored: termination === 'timeout' };
}

export function plannedSlots() {
    const p = buildProtocol(), rows = [];
    for (const role of ROLES) for (const mechanism of MECHANISMS) for (let i = 0; i < p.targetsNotActualCounts.primaryMechanismComponentsByRole[role]; i++)
        rows.push({ slotId: 'p47-slot-' + fingerprint([SEED, role, mechanism, i]).slice(0, 16), role, mechanism,
            targetCandidateCount: 4, candidateIds: [], componentId: null, actualCandidates: 0, assignmentState: 'planned-slot-not-real-family-reservation' });
    return rows;
}
