import {
    cellKey,
    createSeededRandom,
    deepClone,
    hashString,
    moveCell,
    stableStringify
} from './Math.js';
import {
    GLB_GEOMETRY_CALIBRATION_VERSION,
    evaluatePortContinuity
} from './GeometryCalibration.js';
import { createStandardModuleCatalog } from './ModuleCatalog.js';
import { normalizeMotionDesignScenario } from './Scenario.js';

export const FREE_DURATION_VERSION = '6.0-v1';
export const FREE_DURATION_OBJECTIVE_VERSION = 'effective-motion-v1';
export const FREE_DURATION_PHYSICS_VERSION = 'phase5-baseline-pre-reality-calibration';
export const FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS = 0.55;
export const FREE_DURATION_LONG_ROUTE_DEV_INITIAL_SPEED_CELLS = 0.70;
export const FREE_DURATION_ALLOWED_MODELS = Object.freeze(['2.glb', '5.glb', '6.glb', 'MK.glb']);
export const FREE_DURATION_DATA_QUALIFICATION = Object.freeze({
    simulationStatus: 'baseline-simulation',
    calibrationStatus: 'pre-reality-calibration',
    formalTrainingEligible: false
});
export const FREE_DURATION_OBJECTIVE = Object.freeze({
    speedThresholdCellsPerSecond: 0.025,
    routeToleranceCells: 1.1,
    uncapturedPenaltyFactor: 0.25
});

export const DEFAULT_FREE_DURATION_CONFIG = Object.freeze({
    mode: 'free-duration',
    rootSeed: 20260831,
    workspace: Object.freeze({ gridCount: 6, minLayer: 0, maxLayer: 2, maxFootprintCells: 36, supportModelName: '1.glb' }),
    inventory: Object.freeze({ '1.glb': 0, '2.glb': 4, '5.glb': 2, '6.glb': 2, 'MK.glb': 1 }),
    maxFunctionalCount: 6,
    minFunctionalCount: 3,
    maxNodes: 12000,
    candidateLimit: 60,
    maxVariantsPerFamily: 4,
    maxCandidatesPerStart: 2,
    startLayer: 0,
    initialSpeedCells: FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS,
    objective: FREE_DURATION_OBJECTIVE
});

function integer(value, fallback, minimum, maximum = Infinity) {
    const number = Math.floor(Number(value));
    return Number.isFinite(number) ? Math.max(minimum, Math.min(maximum, number)) : fallback;
}

function normalizeInventory(raw = {}, allowedModels = FREE_DURATION_ALLOWED_MODELS) {
    const allowed = new Set(allowedModels);
    const inventory = Object.fromEntries(['1.glb', ...allowedModels].map(modelName => [modelName, 0]));
    for (const [modelName, count] of Object.entries(raw || {})) {
        if (!Object.prototype.hasOwnProperty.call(inventory, modelName)) {
            if (Number(count || 0) > 0) throw new Error(`free-duration 第一版不允许使用 ${modelName}`);
            continue;
        }
        inventory[modelName] = integer(count, 0, 0, 999);
    }
    for (const modelName of allowed) inventory[modelName] ||= 0;
    if (inventory['MK.glb'] < 1) throw new Error('free-duration 至少需要 1 块 MK.glb');
    if ([...allowed].filter(name => !['1.glb', 'MK.glb'].includes(name)).reduce((sum, name) => sum + Number(inventory[name] || 0), 0) < 1) {
        throw new Error('free-duration 至少需要 1 块已验证轨道积木');
    }
    return inventory;
}

export function normalizeFreeDurationConfig(raw = {}, options = {}) {
    const workspace = { ...DEFAULT_FREE_DURATION_CONFIG.workspace, ...(raw.workspace || {}) };
    workspace.gridCount = integer(workspace.gridCount, 6, 3, 30);
    const usesRectangularWorkspace = raw.workspace?.gridCols != null || raw.workspace?.gridRows != null;
    if (usesRectangularWorkspace) {
        workspace.gridCols = integer(workspace.gridCols, workspace.gridCount, 3, 30);
        workspace.gridRows = integer(workspace.gridRows, workspace.gridCount, 3, 30);
    } else {
        delete workspace.gridCols;
        delete workspace.gridRows;
    }
    workspace.minLayer = integer(workspace.minLayer, 0, 0, 30);
    workspace.maxLayer = integer(workspace.maxLayer, 2, workspace.minLayer, 30);
    workspace.maxFootprintCells = integer(
        workspace.maxFootprintCells,
        (workspace.gridCols || workspace.gridCount) * (workspace.gridRows || workspace.gridCount),
        1,
        (workspace.gridCols || workspace.gridCount) * (workspace.gridRows || workspace.gridCount)
    );
    workspace.supportModelName = '1.glb';
    const maxFunctionalCount = integer(raw.maxFunctionalCount, 6, 2, 12);
    const minFunctionalCount = integer(raw.minFunctionalCount, 3, 2, maxFunctionalCount);
    const startLayer = integer(raw.startLayer, 0, workspace.minLayer, workspace.maxLayer);
    const initialSpeedCells = Number(raw.initialSpeedCells ?? DEFAULT_FREE_DURATION_CONFIG.initialSpeedCells);
    if (!Number.isFinite(initialSpeedCells) || initialSpeedCells < 0.05 || initialSpeedCells > 2) {
        throw new Error('free-duration 初始速度必须是0.05～2 cell/s之间的有限数');
    }
    return {
        mode: 'free-duration',
        rootSeed: Number(raw.rootSeed ?? DEFAULT_FREE_DURATION_CONFIG.rootSeed) >>> 0,
        workspace,
        inventory: normalizeInventory(raw.inventory || DEFAULT_FREE_DURATION_CONFIG.inventory, options.allowedModels || FREE_DURATION_ALLOWED_MODELS),
        maxFunctionalCount,
        minFunctionalCount,
        maxNodes: integer(raw.maxNodes, 12000, 1, 1000000),
        candidateLimit: integer(raw.candidateLimit, 60, 1, 500),
        maxVariantsPerFamily: integer(raw.maxVariantsPerFamily, 4, 1, 50),
        maxCandidatesPerStart: integer(raw.maxCandidatesPerStart, 2, 1, 20),
        startLayer,
        initialSpeedCells,
        objective: {
            speedThresholdCellsPerSecond: Number(raw.objective?.speedThresholdCellsPerSecond ?? FREE_DURATION_OBJECTIVE.speedThresholdCellsPerSecond),
            routeToleranceCells: Number(raw.objective?.routeToleranceCells ?? FREE_DURATION_OBJECTIVE.routeToleranceCells),
            uncapturedPenaltyFactor: Number(raw.objective?.uncapturedPenaltyFactor ?? FREE_DURATION_OBJECTIVE.uncapturedPenaltyFactor)
        }
    };
}

export function freeDurationPhysicsVersion(initialSpeedCells = FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS) {
    const speed = Number(initialSpeedCells);
    if (Math.abs(speed - FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS) < 1e-9) return FREE_DURATION_PHYSICS_VERSION;
    return `phase6-long-route-dev-speed-${speed.toFixed(2)}-pre-reality-calibration-v1`;
}

function freeDurationDataQualification(initialSpeedCells) {
    const baseline = Math.abs(Number(initialSpeedCells) - FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS) < 1e-9;
    return {
        ...FREE_DURATION_DATA_QUALIFICATION,
        simulationStatus: baseline ? 'baseline-simulation' : 'long-route-dev-simulation'
    };
}

function verifiedModes(catalog, modelName) {
    const allowedAbility = modelName === '2.glb' ? 'straight' : modelName === 'MK.glb' ? 'end' : 'curve';
    return catalog.modesFor(modelName, mode =>
        mode.geometryStatus === 'verified' &&
        mode.ability === allowedAbility &&
        (modelName === 'MK.glb' || (
            mode.transferType === 'contact' &&
            mode.entryLane === 'top' &&
            mode.exitLane === 'top'
        ))
    ).sort((a, b) => String(a.id).localeCompare(String(b.id)));
}

export function listFreeDurationVerifiedModes(catalog = createStandardModuleCatalog()) {
    return Object.fromEntries(FREE_DURATION_ALLOWED_MODELS.map(modelName => [modelName, verifiedModes(catalog, modelName)]));
}

export function insideFreeDurationWorkspace(position, workspace) {
    const cols = Number(workspace.gridCols || workspace.gridCount);
    const rows = Number(workspace.gridRows || workspace.gridCount);
    return Number.isInteger(position.col) && Number.isInteger(position.row) && Number.isInteger(position.layer) &&
        position.col >= 0 && position.row >= 0 &&
        position.col < cols && position.row < rows &&
        position.layer >= workspace.minLayer && position.layer <= workspace.maxLayer;
}

export function createFreeDurationPlacement(modelName, mode, position, sequenceIndex) {
    return {
        instanceId: `${modelName}#free-${sequenceIndex + 1}`,
        modelName,
        role: modelName === 'MK.glb' ? 'terminal' : sequenceIndex === 0 ? 'start-track' : 'functional',
        col: position.col,
        row: position.row,
        layer: position.layer,
        rotation: Number(mode.rotation || 0),
        modeId: mode.id,
        mode: deepClone(mode)
    };
}

function topologyToken(item) {
    return `${item.modelName}:${item.mode.ability}:${item.mode.inputTravelDir ?? 'x'}>${item.mode.outputDir ?? 'x'}`;
}

function canonicalFamily(sequence) {
    const forward = sequence.map(topologyToken).join('|');
    const reverse = [...sequence].reverse().map(topologyToken).join('|');
    return forward < reverse ? forward : reverse;
}

export function freeDurationCandidateFingerprints(sequence, inventory) {
    const origin = sequence[0];
    const relative = sequence.map(item => ({
        modelName: item.modelName,
        modeId: item.modeId,
        col: item.col - origin.col,
        row: item.row - origin.row,
        layer: item.layer - origin.layer,
        rotation: item.rotation
    }));
    const exact = stableStringify({ inventory, placements: sequence.map(item => ({
        modelName: item.modelName,
        modeId: item.modeId,
        col: item.col,
        row: item.row,
        layer: item.layer,
        rotation: item.rotation
    })) });
    const family = canonicalFamily(sequence);
    return {
        fingerprint: `fd-${hashString(exact).toString(16).padStart(8, '0')}`,
        translationFingerprint: `fd-rel-${hashString(stableStringify(relative)).toString(16).padStart(8, '0')}`,
        routeFamilyId: `fd-family-${hashString(family).toString(16).padStart(8, '0')}`
    };
}

export function buildFreeDurationConnection(previous, next, type) {
    const geometry = evaluatePortContinuity(previous, next, { mode: 'strict', edgeType: type });
    return {
        from: previous.instanceId,
        to: next.instanceId,
        type,
        geometry: {
            ok: geometry.ok,
            hardConstraintPassed: geometry.hardConstraintPassed !== false,
            status: geometry.status,
            reasons: [...(geometry.reasons || [])],
            distanceCells: geometry.distanceCells ?? null,
            directionErrorDegrees: geometry.directionErrorDegrees ?? null,
            heightErrorCells: geometry.heightErrorCells ?? null,
            horizontalErrorCells: geometry.horizontalErrorCells ?? null,
            colliderCheck: geometry.colliderCheck || null
        }
    };
}

function buildScenario(config, sequence) {
    const start = sequence[0];
    const end = sequence[sequence.length - 1];
    const inputPoint = start.mode.geometryPorts?.input?.point || { x: 0, y: 0, z: 0 };
    const travel = [
        { x: 1, z: 0 },
        { x: 0, z: 1 },
        { x: -1, z: 0 },
        { x: 0, z: -1 }
    ][Number(start.mode.inputTravelDir ?? 0)];
    const trackInsetCells = 0.22;
    return normalizeMotionDesignScenario({
        name: `自由时长候选 ${sequence.length} 块`,
        workspace: config.workspace,
        start: {
            modelName: start.modelName,
            position: { col: start.col, row: start.row, layer: start.layer },
            direction: Number(start.mode.inputTravelDir ?? start.mode.outputDir ?? 0),
            initialSpeedCells: config.initialSpeedCells,
            initialVerticalSpeedCells: 0,
            initialPositionLocalCells: {
                x: Number(inputPoint.x || 0) + travel.x * trackInsetCells,
                z: Number(inputPoint.z || 0) + travel.z * trackInsetCells
            },
            initialTrackInsetCells: trackInsetCells,
            initializationSemantics: Math.abs(config.initialSpeedCells - FREE_DURATION_BASELINE_INITIAL_SPEED_CELLS) < 1e-9
                ? 'baseline-boundary-condition-at-verified-input-port'
                : 'long-route-dev-boundary-condition-at-verified-input-port'
        },
        end: {
            modelName: 'MK.glb',
            position: { col: end.col, row: end.row, layer: end.layer },
            direction: Number(end.mode.inputTravelDir ?? 0)
        },
        inventory: config.inventory,
        planning: {
            referenceMode: 'unguided',
            geometryValidationMode: 'strict',
            requireAllFunctionalUsed: false,
            allowFlight: false,
            allowReverseTransitions: false,
            beamWidth: 16,
            maxNodes: config.maxNodes,
            robustTrials: 1,
            maxSimulationTime: 30,
            maxStallTime: 5,
            strictVisitOrder: true,
            seed: config.rootSeed
        },
        freeDurationObjective: deepClone(config.objective),
        dataQualification: freeDurationDataQualification(config.initialSpeedCells)
    });
}

function inventoryUsed(sequence) {
    return sequence.reduce((counts, item) => {
        counts[item.modelName] = Number(counts[item.modelName] || 0) + 1;
        return counts;
    }, {});
}

export function buildFreeDurationCandidate(config, sequence, connections, searchSnapshot) {
    const ids = freeDurationCandidateFingerprints(sequence, config.inventory);
    const scenario = buildScenario(config, sequence);
    const design = {
        version: 1,
        phase: '6.0-free-duration',
        planningMode: 'free-duration',
        scenario: deepClone(scenario),
        functionalSequence: deepClone(sequence),
        supportPlacements: [],
        placements: deepClone(sequence),
        eventEdges: deepClone(connections),
        constraints: {
            geometryValidationMode: 'strict',
            geometryVerified: true,
            noCycles: true,
            supportPolicy: 'automatic-not-counted; zero required for baseline-layer routes',
            unusedFunctionalCount: Object.entries(config.inventory).reduce((sum, [name, count]) =>
                name === '1.glb' ? sum : sum + Math.max(0, count - Number(inventoryUsed(sequence)[name] || 0)), 0)
        },
        search: deepClone(searchSnapshot),
        metrics: {
            physicalValidation: null,
            effectiveMotion: null
        }
    };
    return {
        candidateId: `fd-${config.rootSeed}-${ids.fingerprint.slice(3)}`,
        ...ids,
        rootSeed: config.rootSeed,
        inventory: deepClone(config.inventory),
        workspace: deepClone(config.workspace),
        functionalSequence: deepClone(sequence),
        connections: deepClone(connections),
        inventoryUsed: inventoryUsed(sequence),
        geometryStatus: 'geometry-verified',
        geometryFailureReasons: [],
        search: deepClone(searchSnapshot),
        rapierStatus: 'not-run',
        effectiveMotionTime: null,
        captured: null,
        trajectoryLength: null,
        failureType: null,
        failurePosition: null,
        score: null,
        geometryVersion: GLB_GEOMETRY_CALIBRATION_VERSION,
        physicsVersion: freeDurationPhysicsVersion(config.initialSpeedCells),
        objectiveVersion: FREE_DURATION_OBJECTIVE_VERSION,
        dataQualification: freeDurationDataQualification(config.initialSpeedCells),
        scenario,
        design
    };
}

function shuffledDeterministic(items, random) {
    return items.map((item, index) => ({ item, index, key: random() }))
        .sort((a, b) => a.key - b.key || a.index - b.index)
        .map(entry => entry.item);
}

function rejectionCounter() {
    return {
        'model-not-verified-or-out-of-scope': 0,
        'inventory-exhausted': 0,
        'workspace-boundary': 0,
        'position-overlap-or-cycle': 0,
        'port-distance-exceeds-tolerance': 0,
        'ports-not-on-same-shared-boundary': 0,
        'track-height-mismatch': 0,
        'port-direction-mismatch': 0,
        'terminal-too-early': 0,
        'family-variant-limit': 0,
        'duplicate-candidate': 0
    };
}

function recordGeometryRejection(rejections, geometry) {
    const reasons = geometry?.reasons?.length ? geometry.reasons : ['model-not-verified-or-out-of-scope'];
    for (const reason of reasons) rejections[reason] = Number(rejections[reason] || 0) + 1;
}

export function generateFreeDurationCandidates(rawConfig = {}, options = {}) {
    const config = normalizeFreeDurationConfig(rawConfig);
    const catalog = options.catalog || createStandardModuleCatalog();
    const modeTable = listFreeDurationVerifiedModes(catalog);
    for (const modelName of FREE_DURATION_ALLOWED_MODELS) {
        if (!modeTable[modelName].length) throw new Error(`${modelName} 没有可用于阶段6.0的verified静态能力`);
    }
    const random = createSeededRandom(config.rootSeed);
    const trackModels = ['2.glb', '5.glb', '6.glb'];
    const starts = [];
    for (let row = 0; row < (config.workspace.gridRows || config.workspace.gridCount); row++) {
        for (let col = 0; col < (config.workspace.gridCols || config.workspace.gridCount); col++) {
            for (const modelName of trackModels) {
                if (config.inventory[modelName] < 1) continue;
                for (const mode of modeTable[modelName]) {
                    starts.push(createFreeDurationPlacement(modelName, mode, { col, row, layer: config.startLayer }, 0));
                }
            }
        }
    }
    const orderedStarts = shuffledDeterministic(starts, random);
    const orderedTrackChoices = shuffledDeterministic(
        trackModels.flatMap(modelName => modeTable[modelName].map(mode => ({ modelName, mode }))),
        random
    );
    const orderedTerminals = shuffledDeterministic(modeTable['MK.glb'], random);
    const candidates = [];
    const fingerprints = new Set();
    const familyCounts = new Map();
    const rejections = rejectionCounter();
    let nodesExpanded = 0;
    let generatedBeforeDeduplication = 0;
    let budgetExceeded = false;
    let currentStartCandidateCeiling = Infinity;

    const considerTerminal = (sequence, occupied, used, connections) => {
        if (sequence.length + 1 < config.minFunctionalCount) {
            rejections['terminal-too-early']++;
            return;
        }
        if (used['MK.glb'] >= config.inventory['MK.glb']) {
            rejections['inventory-exhausted']++;
            return;
        }
        const previous = sequence[sequence.length - 1];
        const position = moveCell(previous, previous.mode.outputDir);
        if (!insideFreeDurationWorkspace(position, config.workspace)) {
            rejections['workspace-boundary']++;
            return;
        }
        if (occupied.has(cellKey(position))) {
            rejections['position-overlap-or-cycle']++;
            return;
        }
        for (const mode of orderedTerminals) {
            if (candidates.length >= currentStartCandidateCeiling) break;
            if (Number(mode.inputTravelDir) !== Number(previous.mode.outputDir)) continue;
            const terminal = createFreeDurationPlacement('MK.glb', mode, position, sequence.length);
            const connection = buildFreeDurationConnection(previous, terminal, 'capture');
            if (!connection.geometry.ok || !connection.geometry.hardConstraintPassed) {
                recordGeometryRejection(rejections, connection.geometry);
                continue;
            }
            generatedBeforeDeduplication++;
            const fullSequence = sequence.concat(terminal);
            const fullConnections = connections.concat(connection);
            const ids = freeDurationCandidateFingerprints(fullSequence, config.inventory);
            if (fingerprints.has(ids.fingerprint)) {
                rejections['duplicate-candidate']++;
                continue;
            }
            const familyCount = Number(familyCounts.get(ids.routeFamilyId) || 0);
            if (familyCount >= config.maxVariantsPerFamily) {
                rejections['family-variant-limit']++;
                continue;
            }
            fingerprints.add(ids.fingerprint);
            familyCounts.set(ids.routeFamilyId, familyCount + 1);
            candidates.push(buildFreeDurationCandidate(config, fullSequence, fullConnections, {
                nodesExpanded,
                maxNodes: config.maxNodes,
                budgetStatus: 'within-budget'
            }));
        }
    };

    const dfs = (sequence, occupied, used, connections) => {
        if (candidates.length >= config.candidateLimit || candidates.length >= currentStartCandidateCeiling || budgetExceeded) return;
        if (nodesExpanded >= config.maxNodes) {
            budgetExceeded = true;
            return;
        }
        nodesExpanded++;
        considerTerminal(sequence, occupied, used, connections);
        if (sequence.length + 1 >= config.maxFunctionalCount) return;
        const previous = sequence[sequence.length - 1];
        const nextPosition = moveCell(previous, previous.mode.outputDir);
        if (!insideFreeDurationWorkspace(nextPosition, config.workspace)) {
            rejections['workspace-boundary']++;
            return;
        }
        if (occupied.has(cellKey(nextPosition))) {
            rejections['position-overlap-or-cycle']++;
            return;
        }
        for (const choice of orderedTrackChoices) {
            if (candidates.length >= config.candidateLimit || candidates.length >= currentStartCandidateCeiling || budgetExceeded) break;
            if (used[choice.modelName] >= config.inventory[choice.modelName]) {
                rejections['inventory-exhausted']++;
                continue;
            }
            if (Number(choice.mode.inputTravelDir) !== Number(previous.mode.outputDir)) continue;
            const next = createFreeDurationPlacement(choice.modelName, choice.mode, nextPosition, sequence.length);
            const connection = buildFreeDurationConnection(previous, next, 'contact');
            if (!connection.geometry.ok || !connection.geometry.hardConstraintPassed) {
                recordGeometryRejection(rejections, connection.geometry);
                continue;
            }
            const nextOccupied = new Set(occupied);
            nextOccupied.add(cellKey(nextPosition));
            dfs(
                sequence.concat(next),
                nextOccupied,
                { ...used, [choice.modelName]: Number(used[choice.modelName] || 0) + 1 },
                connections.concat(connection)
            );
        }
    };

    for (const start of orderedStarts) {
        if (candidates.length >= config.candidateLimit || budgetExceeded) break;
        currentStartCandidateCeiling = Math.min(
            config.candidateLimit,
            candidates.length + config.maxCandidatesPerStart
        );
        dfs([start], new Set([cellKey(start)]), { [start.modelName]: 1, 'MK.glb': 0 }, []);
    }
    for (const candidate of candidates) {
        candidate.search.nodesExpanded = nodesExpanded;
        candidate.search.budgetStatus = budgetExceeded ? 'search-budget-exceeded' : 'within-budget';
        candidate.design.search = deepClone(candidate.search);
    }
    return {
        version: FREE_DURATION_VERSION,
        phase: '6.0-free-duration',
        mode: 'free-duration',
        rootSeed: config.rootSeed,
        config,
        generatedBeforeDeduplication,
        uniqueCandidates: candidates.length,
        candidates,
        rejections,
        search: {
            nodesExpanded,
            maxNodes: config.maxNodes,
            status: budgetExceeded ? 'search-budget-exceeded' : 'completed',
            candidateLimitReached: candidates.length >= config.candidateLimit
        },
        modeWhitelist: Object.fromEntries(Object.entries(modeTable).map(([name, modes]) => [name, modes.map(mode => mode.id)])),
        forbiddenCapabilities: ['drop', 'release', 'flight', 'trigger', 'dynamic', 'fallback'],
        dataQualification: deepClone(FREE_DURATION_DATA_QUALIFICATION)
    };
}

export function generateFreeDurationSmokeBatch(rawConfig = {}, options = {}) {
    const base = normalizeFreeDurationConfig(rawConfig);
    const profiles = options.inventoryProfiles || [
        { id: 'straight-biased', inventory: { '1.glb': 0, '2.glb': 4, '5.glb': 1, '6.glb': 1, 'MK.glb': 1 } },
        { id: 'turn-biased', inventory: { '1.glb': 0, '2.glb': 2, '5.glb': 3, '6.glb': 3, 'MK.glb': 1 } },
        { id: 'balanced', inventory: { '1.glb': 0, '2.glb': 3, '5.glb': 2, '6.glb': 2, 'MK.glb': 1 } }
    ];
    const perProfileLimit = Math.max(1, Math.ceil(base.candidateLimit / profiles.length));
    const batches = profiles.map(profile => generateFreeDurationCandidates({
        ...base,
        inventory: profile.inventory,
        candidateLimit: perProfileLimit
    }, options));
    const seen = new Set();
    const candidates = [];
    const rejections = rejectionCounter();
    let generatedBeforeDeduplication = 0;
    for (let index = 0; index < batches.length; index++) {
        const batch = batches[index];
        generatedBeforeDeduplication += batch.generatedBeforeDeduplication;
        for (const [reason, count] of Object.entries(batch.rejections)) {
            rejections[reason] = Number(rejections[reason] || 0) + Number(count || 0);
        }
        for (const candidate of batch.candidates) {
            if (candidates.length >= base.candidateLimit) break;
            if (seen.has(candidate.candidateId)) {
                rejections['duplicate-candidate']++;
                continue;
            }
            seen.add(candidate.candidateId);
            candidate.inventoryProfile = profiles[index].id;
            candidates.push(candidate);
        }
    }
    return {
        version: FREE_DURATION_VERSION,
        phase: '6.0-free-duration-smoke',
        mode: 'free-duration',
        rootSeed: base.rootSeed,
        config: base,
        inventoryProfiles: profiles.map(profile => ({ id: profile.id, inventory: deepClone(profile.inventory) })),
        generatedBeforeDeduplication,
        uniqueCandidates: candidates.length,
        candidates,
        rejections,
        search: {
            nodesExpanded: batches.reduce((sum, batch) => sum + batch.search.nodesExpanded, 0),
            maxNodes: base.maxNodes * batches.length,
            status: batches.some(batch => batch.search.status === 'search-budget-exceeded')
                ? 'search-budget-exceeded'
                : 'completed',
            profileStatuses: batches.map((batch, index) => ({
                profileId: profiles[index].id,
                status: batch.search.status,
                candidates: batch.uniqueCandidates,
                nodesExpanded: batch.search.nodesExpanded
            }))
        },
        modeWhitelist: batches[0]?.modeWhitelist || {},
        forbiddenCapabilities: ['drop', 'release', 'flight', 'trigger', 'dynamic', 'fallback'],
        dataQualification: deepClone(FREE_DURATION_DATA_QUALIFICATION)
    };
}

function distance2d(point, start, end) {
    const dx = Number(end.x) - Number(start.x);
    const dz = Number(end.z) - Number(start.z);
    const denominator = dx * dx + dz * dz;
    if (denominator <= 1e-9) return Math.hypot(Number(point.x) - Number(start.x), Number(point.z) - Number(start.z));
    const t = Math.max(0, Math.min(1,
        ((Number(point.x) - Number(start.x)) * dx + (Number(point.z) - Number(start.z)) * dz) / denominator
    ));
    return Math.hypot(
        Number(point.x) - (Number(start.x) + dx * t),
        Number(point.z) - (Number(start.z) + dz * t)
    );
}

function minimumRouteDistance(point, centers) {
    if (!centers?.length) return 0;
    if (centers.length === 1) return Math.hypot(Number(point.x) - Number(centers[0].x), Number(point.z) - Number(centers[0].z));
    let minimum = Infinity;
    for (let index = 0; index < centers.length - 1; index++) {
        minimum = Math.min(minimum, distance2d(point, centers[index], centers[index + 1]));
    }
    return minimum;
}

export function evaluateEffectiveMotionTrial(trialResult, options = {}) {
    const trajectory = Array.isArray(trialResult?.trajectory) ? trialResult.trajectory : [];
    const cellSize = Math.max(1e-9, Number(options.cellSize || 1));
    const speedThreshold = Number(options.speedThresholdCellsPerSecond ?? FREE_DURATION_OBJECTIVE.speedThresholdCellsPerSecond) * cellSize;
    const routeTolerance = Number(options.routeToleranceCells ?? FREE_DURATION_OBJECTIVE.routeToleranceCells) * cellSize;
    const routeCenters = options.routeCenters || null;
    let effectiveMotionTime = 0;
    let trajectoryLength = 0;
    for (let index = 1; index < trajectory.length; index++) {
        const previous = trajectory[index - 1];
        const current = trajectory[index];
        const dt = Math.max(0, Number(current.time || 0) - Number(previous.time || 0));
        const segment = Math.hypot(
            Number(current.x || 0) - Number(previous.x || 0),
            Number(current.y || 0) - Number(previous.y || 0),
            Number(current.z || 0) - Number(previous.z || 0)
        );
        trajectoryLength += segment / cellSize;
        const moving = (Number(previous.speed || 0) + Number(current.speed || 0)) / 2 > speedThreshold;
        const onRoute = !routeCenters || minimumRouteDistance(current, routeCenters) <= routeTolerance;
        if (moving && onRoute) effectiveMotionTime += dt;
    }
    const captured = trialResult?.ok === true && trialResult?.reason === 'captured';
    const penalty = captured ? 1 : Number(options.uncapturedPenaltyFactor ?? FREE_DURATION_OBJECTIVE.uncapturedPenaltyFactor);
    return {
        effectiveMotionTime,
        captured,
        trajectoryLength,
        failureType: captured ? null : trialResult?.reason || 'physics-error',
        failurePosition: captured ? null : {
            sequenceIndex: trialResult?.expectedSequenceIndex ?? null,
            position: trialResult?.last ? deepClone(trialResult.last) : null
        },
        score: effectiveMotionTime * penalty,
        speedThresholdCellsPerSecond: speedThreshold / cellSize,
        routeToleranceCells: routeTolerance / cellSize,
        uncapturedPenaltyFactor: penalty
    };
}

export function applyFreeDurationPhysicalResult(candidate, summary, options = {}) {
    if (!candidate || !summary) throw new Error('候选和Rapier结果不能为空');
    const trial = summary.trialResults?.[0];
    if (!trial) throw new Error('Rapier结果缺少试验轨迹');
    const metrics = evaluateEffectiveMotionTrial(trial, options);
    if (metrics.failurePosition?.sequenceIndex != null) {
        const placement = candidate.functionalSequence?.[metrics.failurePosition.sequenceIndex];
        metrics.failurePosition.modelName = placement?.modelName || null;
        metrics.failurePosition.instanceId = placement?.instanceId || null;
    }
    candidate.rapierStatus = 'completed';
    candidate.effectiveMotionTime = metrics.effectiveMotionTime;
    candidate.captured = metrics.captured;
    candidate.trajectoryLength = metrics.trajectoryLength;
    candidate.failureType = metrics.failureType;
    candidate.failurePosition = metrics.failurePosition;
    candidate.score = metrics.score;
    candidate.design.metrics.physicalValidation = deepClone(summary);
    candidate.design.metrics.effectiveMotion = deepClone(metrics);
    return candidate;
}

export function summarizeFreeDurationBatch(batch) {
    const candidates = batch?.candidates || [];
    const completed = candidates.filter(candidate => candidate.rapierStatus === 'completed');
    const captured = completed.filter(candidate => candidate.captured === true);
    return {
        phase: '6.0-free-duration',
        rootSeed: batch?.rootSeed ?? null,
        candidates: candidates.length,
        generatedBeforeDeduplication: Number(batch?.generatedBeforeDeduplication || 0),
        rapierCompleted: completed.length,
        captured: captured.length,
        captureRate: completed.length ? captured.length / completed.length : null,
        meanEffectiveMotionTime: completed.length
            ? completed.reduce((sum, item) => sum + Number(item.effectiveMotionTime || 0), 0) / completed.length
            : null,
        bestCandidateId: [...completed].sort((a, b) => Number(b.score || 0) - Number(a.score || 0))[0]?.candidateId || null,
        search: deepClone(batch?.search || {}),
        rejections: deepClone(batch?.rejections || {}),
        dataQualification: deepClone(FREE_DURATION_DATA_QUALIFICATION)
    };
}
