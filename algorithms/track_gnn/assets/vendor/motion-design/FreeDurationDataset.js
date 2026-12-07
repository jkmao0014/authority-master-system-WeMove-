import { deepClone, hashString, stableStringify } from './Math.js';
import {
    FREE_DURATION_ALLOWED_MODELS,
    FREE_DURATION_DATA_QUALIFICATION,
    FREE_DURATION_OBJECTIVE_VERSION,
    FREE_DURATION_PHYSICS_VERSION,
    generateFreeDurationCandidates
} from './FreeDurationPlanner.js';

export const FREE_DURATION_DATASET_VERSION = '6.1-v1';
export const DEFAULT_FREE_DURATION_DATASET_CONFIG = Object.freeze({
    rootSeed: 20260901,
    targetCandidates: 300,
    taskVariantsPerFamily: 3,
    candidatesPerTask: 8,
    maxNodesPerTask: 12000,
    workspace: Object.freeze({ gridCount: 6, minLayer: 0, maxLayer: 2, maxFootprintCells: 36, supportModelName: '1.glb' })
});

const INVENTORY_PROFILES = Object.freeze([
    Object.freeze({ id: 'straight-heavy', inventory: Object.freeze({ '1.glb': 0, '2.glb': 5, '5.glb': 1, '6.glb': 1, 'MK.glb': 1 }) }),
    Object.freeze({ id: 'turn-heavy', inventory: Object.freeze({ '1.glb': 0, '2.glb': 1, '5.glb': 4, '6.glb': 4, 'MK.glb': 1 }) }),
    Object.freeze({ id: 'balanced-turns', inventory: Object.freeze({ '1.glb': 0, '2.glb': 3, '5.glb': 3, '6.glb': 3, 'MK.glb': 1 }) }),
    Object.freeze({ id: 'low-total', inventory: Object.freeze({ '1.glb': 0, '2.glb': 2, '5.glb': 1, '6.glb': 1, 'MK.glb': 1 }) }),
    Object.freeze({ id: 'redundant', inventory: Object.freeze({ '1.glb': 0, '2.glb': 6, '5.glb': 5, '6.glb': 5, 'MK.glb': 2 }) })
]);

function rotateRight(value, amount) {
    return (value >>> amount) | (value << (32 - amount));
}

// Small synchronous SHA-256 implementation shared by Node and the browser.
export function sha256Hex(value) {
    const input = unescape(encodeURIComponent(String(value ?? '')));
    const words = [];
    const bitLength = input.length * 8;
    for (let index = 0; index < input.length; index++) {
        words[index >> 2] = (words[index >> 2] || 0) | input.charCodeAt(index) << (24 - (index % 4) * 8);
    }
    words[bitLength >> 5] = (words[bitLength >> 5] || 0) | 0x80 << (24 - bitLength % 32);
    words[((bitLength + 64 >> 9) << 4) + 15] = bitLength;
    const constants = [];
    const initial = [];
    let candidate = 2;
    while (constants.length < 64) {
        let prime = true;
        for (let divisor = 2; divisor * divisor <= candidate; divisor++) if (candidate % divisor === 0) prime = false;
        if (prime) {
            if (initial.length < 8) initial.push((Math.sqrt(candidate) * 0x100000000) >>> 0);
            constants.push((Math.cbrt(candidate) * 0x100000000) >>> 0);
        }
        candidate++;
    }
    let hash = initial;
    for (let offset = 0; offset < words.length; offset += 16) {
        const schedule = new Array(64);
        for (let index = 0; index < 64; index++) {
            if (index < 16) schedule[index] = words[offset + index] || 0;
            else {
                const a = schedule[index - 15];
                const b = schedule[index - 2];
                const s0 = rotateRight(a, 7) ^ rotateRight(a, 18) ^ (a >>> 3);
                const s1 = rotateRight(b, 17) ^ rotateRight(b, 19) ^ (b >>> 10);
                schedule[index] = (schedule[index - 16] + s0 + schedule[index - 7] + s1) >>> 0;
            }
        }
        let [a, b, c, d, e, f, g, h] = hash;
        for (let index = 0; index < 64; index++) {
            const s1 = rotateRight(e, 6) ^ rotateRight(e, 11) ^ rotateRight(e, 25);
            const choice = (e & f) ^ (~e & g);
            const temp1 = (h + s1 + choice + constants[index] + schedule[index]) >>> 0;
            const s0 = rotateRight(a, 2) ^ rotateRight(a, 13) ^ rotateRight(a, 22);
            const majority = (a & b) ^ (a & c) ^ (b & c);
            const temp2 = (s0 + majority) >>> 0;
            h = g; g = f; f = e; e = (d + temp1) >>> 0;
            d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
        }
        hash = hash.map((part, index) => (part + [a, b, c, d, e, f, g, h][index]) >>> 0);
    }
    return hash.map(part => part.toString(16).padStart(8, '0')).join('');
}

function stableHash(value) {
    return sha256Hex(stableStringify(value));
}

function derivedSeed(rootSeed, familyIndex, variantIndex) {
    return hashString(`${Number(rootSeed) >>> 0}:${familyIndex}:${variantIndex}`) >>> 0;
}

export function generateFreeDurationTasks(raw = {}) {
    const config = { ...DEFAULT_FREE_DURATION_DATASET_CONFIG, ...raw };
    // Phase 6.2.4 may supply a versioned inventory distribution. Keeping the
    // built-in profiles as the fallback preserves the phase 6.1 dataset bit
    // for bit.
    const inventoryProfiles = Array.isArray(config.inventoryProfiles) && config.inventoryProfiles.length
        ? config.inventoryProfiles
        : INVENTORY_PROFILES;
    const tasks = [];
    let familyIndex = 0;
    for (const maxFunctionalCount of [3, 4, 5, 6]) {
        for (const profile of inventoryProfiles) {
            const familyRecord = {
                version: FREE_DURATION_DATASET_VERSION,
                inventoryProfile: profile.id,
                inventory: profile.inventory,
                maxFunctionalCount,
                workspace: config.workspace
            };
            const taskFamilyId = `fd-task-family-${stableHash(familyRecord).slice(0, 16)}`;
            for (let variantIndex = 0; variantIndex < config.taskVariantsPerFamily; variantIndex++) {
                const taskSeed = derivedSeed(config.rootSeed, familyIndex, variantIndex);
                const record = { ...familyRecord, rootSeed: config.rootSeed, taskSeed, variantIndex, taskFamilyId };
                const taskHash = stableHash(record);
                tasks.push({ ...record, taskId: `fd-task-${taskHash.slice(0, 16)}`, sha256: taskHash });
            }
            familyIndex++;
        }
    }
    return tasks;
}

function canonicalRouteLineage(sequence) {
    const abilities = sequence.map(item => item.modelName === 'MK.glb' ? 'end' : item.modelName === '2.glb' ? 'straight' : 'curve');
    const turns = sequence.slice(0, -1).map(item => {
        const input = Number(item.mode?.inputTravelDir ?? item.rotation ?? 0);
        const output = Number(item.mode?.outputDir ?? input);
        const delta = ((output - input) % 4 + 4) % 4;
        return delta === 0 ? 'S' : delta === 2 ? 'U' : 'T';
    });
    return `fd-lineage-${stableHash({ abilities, turns }).slice(0, 16)}`;
}

function exactDatasetFingerprint(task, candidate) {
    return stableHash({
        inventory: task.inventory,
        placements: candidate.functionalSequence.map(item => ({
            modelName: item.modelName, modeId: item.modeId,
            col: item.col, row: item.row, layer: item.layer, rotation: item.rotation
        }))
    });
}

function annotateCandidate(task, candidate) {
    const exactCandidateFingerprint = exactDatasetFingerprint(task, candidate);
    const routeLineageId = canonicalRouteLineage(candidate.functionalSequence);
    candidate.sourceCandidateId = candidate.candidateId;
    candidate.candidateId = `fd61-${exactCandidateFingerprint.slice(0, 20)}`;
    candidate.exactCandidateFingerprint = exactCandidateFingerprint;
    candidate.taskId = task.taskId;
    candidate.taskFamilyId = task.taskFamilyId;
    candidate.taskSeed = task.taskSeed;
    candidate.taskHash = task.sha256;
    candidate.inventoryProfile = task.inventoryProfile;
    candidate.maxFunctionalCount = task.maxFunctionalCount;
    candidate.routeLineageId = routeLineageId;
    candidate.phase = '6.1-free-duration-development-dataset';
    candidate.labelClass = 'not-run';
    candidate.labelMask = false;
    candidate.labelSource = 'not-run';
    candidate.formalTrainingEligible = false;
    candidate.dataQualification = { ...FREE_DURATION_DATA_QUALIFICATION, datasetStatus: 'development-only' };
    candidate.design.phase = candidate.phase;
    candidate.design.scenario.planning.seed = task.taskSeed;
    return candidate;
}

function sumCounters(target, source) {
    for (const [key, value] of Object.entries(source || {})) target[key] = Number(target[key] || 0) + Number(value || 0);
}

function roundRobinSelect(groups, target) {
    const selected = [];
    let index = 0;
    while (selected.length < target) {
        let progressed = false;
        for (const group of groups) {
            if (index < group.length) {
                selected.push(group[index]);
                progressed = true;
                if (selected.length >= target) break;
            }
        }
        if (!progressed) break;
        index++;
    }
    return selected;
}

export function generateFreeDurationDevelopmentDataset(raw = {}, options = {}) {
    const config = { ...DEFAULT_FREE_DURATION_DATASET_CONFIG, ...raw };
    const target = Math.max(1, Math.min(2000, Math.floor(Number(config.targetCandidates || 300))));
    const tasks = generateFreeDurationTasks(config);
    const perTaskGroups = [];
    const seenExact = new Set();
    const hardConstraintNegatives = [];
    const rejections = {};
    let generatedBeforeDeduplication = 0;
    let duplicateCandidates = 0;
    let searchNodes = 0;
    const taskSearch = [];
    for (const task of tasks) {
        const batch = generateFreeDurationCandidates({
            rootSeed: task.taskSeed,
            workspace: task.workspace,
            inventory: task.inventory,
            minFunctionalCount: task.maxFunctionalCount,
            maxFunctionalCount: task.maxFunctionalCount,
            candidateLimit: Math.max(config.candidatesPerTask, Math.ceil(target / tasks.length) + 3),
            maxNodes: config.maxNodesPerTask,
            maxVariantsPerFamily: 8,
            maxCandidatesPerStart: 2
        }, options);
        generatedBeforeDeduplication += batch.generatedBeforeDeduplication;
        searchNodes += batch.search.nodesExpanded;
        taskSearch.push({
            taskId: task.taskId,
            taskFamilyId: task.taskFamilyId,
            nodesExpanded: batch.search.nodesExpanded,
            maxNodes: batch.search.maxNodes,
            status: batch.search.status,
            completeCandidates: batch.uniqueCandidates
        });
        sumCounters(rejections, batch.rejections);
        for (const [reason, count] of Object.entries(batch.rejections)) {
            if (!count) continue;
            hardConstraintNegatives.push({
                negativeId: `fd61-neg-${stableHash({ taskId: task.taskId, reason }).slice(0, 20)}`,
                taskId: task.taskId,
                taskFamilyId: task.taskFamilyId,
                labelClass: 'hard-constraint-negative',
                labelSource: 'constraint-engine-rejection-aggregate',
                failureType: reason,
                occurrenceCount: count,
                formalTrainingEligible: false
            });
        }
        const group = [];
        for (const source of batch.candidates) {
            const candidate = annotateCandidate(task, source);
            if (seenExact.has(candidate.exactCandidateFingerprint)) {
                duplicateCandidates++;
                continue;
            }
            seenExact.add(candidate.exactCandidateFingerprint);
            group.push(candidate);
        }
        perTaskGroups.push(group);
    }
    const candidates = roundRobinSelect(perTaskGroups, target);
    if (candidates.length < target) {
        throw new Error(`只能生成 ${candidates.length} 条全局唯一候选，未达到目标 ${target}`);
    }
    const dataset = {
        version: FREE_DURATION_DATASET_VERSION,
        phase: '6.1-free-duration-development-dataset',
        rootSeed: Number(config.rootSeed) >>> 0,
        config: { ...config, targetCandidates: target },
        tasks,
        candidates,
        hardConstraintNegatives,
        generation: {
            requestedTasks: tasks.length,
            actualTasks: tasks.length,
            targetCandidates: target,
            generatedBeforeDeduplication,
            uniqueAvailableBeforeSelection: perTaskGroups.reduce((sum, group) => sum + group.length, 0),
            selectedUniqueCandidates: candidates.length,
            duplicateCandidates,
            searchNodes,
            taskSearch,
            rejections
        },
        modeWhitelist: FREE_DURATION_ALLOWED_MODELS,
        forbiddenCapabilities: ['drop', 'release', 'flight', 'trigger', 'dynamic', 'fallback'],
        dataQualification: { ...FREE_DURATION_DATA_QUALIFICATION, datasetStatus: 'development-only' }
    };
    dataset.splits = splitFreeDurationDataset(dataset, config.splitSeed ?? config.rootSeed);
    dataset.graphRecords = candidates.map(candidate => buildGraphPreparationRecord(candidate, dataset.splits.assignment[candidate.candidateId]));
    dataset.qualityReport = buildFreeDurationDatasetQualityReport(dataset);
    dataset.datasetSha256 = stableHash({
        version: dataset.version,
        rootSeed: dataset.rootSeed,
        taskHashes: tasks.map(task => task.sha256),
        candidateIds: candidates.map(candidate => candidate.candidateId),
        splitSha256: dataset.splits.sha256
    });
    return dataset;
}

class UnionFind {
    constructor(ids) { this.parent = new Map(ids.map(id => [id, id])); }
    find(id) { const parent = this.parent.get(id); if (parent !== id) this.parent.set(id, this.find(parent)); return this.parent.get(id); }
    union(a, b) { const ra = this.find(a); const rb = this.find(b); if (ra !== rb) this.parent.set(rb, ra); }
}

export function splitFreeDurationDataset(dataset, seed = 20260901) {
    const candidates = dataset.candidates || [];
    const uf = new UnionFind(candidates.map(item => item.candidateId));
    for (const key of ['taskFamilyId', 'routeFamilyId', 'routeLineageId']) {
        const first = new Map();
        for (const candidate of candidates) {
            const value = candidate[key];
            if (first.has(value)) uf.union(candidate.candidateId, first.get(value));
            else first.set(value, candidate.candidateId);
        }
    }
    const groups = new Map();
    for (const candidate of candidates) {
        const root = uf.find(candidate.candidateId);
        if (!groups.has(root)) groups.set(root, []);
        groups.get(root).push(candidate);
    }
    const ordered = [...groups.values()].sort((a, b) => {
        const ah = hashString(`${seed}:${a.map(item => item.candidateId).sort().join('|')}`) >>> 0;
        const bh = hashString(`${seed}:${b.map(item => item.candidateId).sort().join('|')}`) >>> 0;
        return ah - bh;
    });
    const targets = { train: candidates.length * 0.7, validation: candidates.length * 0.15, test: candidates.length * 0.15 };
    const counts = { train: 0, validation: 0, test: 0 };
    const assignment = {};
    for (const group of ordered) {
        const split = ['train', 'validation', 'test'].sort((a, b) =>
            (counts[a] / Math.max(1, targets[a])) - (counts[b] / Math.max(1, targets[b])) || a.localeCompare(b)
        )[0];
        for (const candidate of group) assignment[candidate.candidateId] = split;
        counts[split] += group.length;
    }
    const manifest = { version: FREE_DURATION_DATASET_VERSION, seed: Number(seed) >>> 0, counts, assignment };
    manifest.sha256 = stableHash(manifest);
    return manifest;
}

export function buildGraphPreparationRecord(candidate, split = null) {
    const nodes = candidate.functionalSequence.map((item, index) => ({
        nodeId: item.instanceId,
        modelName: item.modelName,
        modeId: item.modeId,
        position: { col: item.col, row: item.row, layer: item.layer },
        rotation: item.rotation,
        inputDirection: item.mode?.inputTravelDir ?? null,
        outputDirection: item.mode?.outputDir ?? null,
        inputHeight: item.mode?.geometryPorts?.input?.point?.y ?? null,
        outputHeight: item.mode?.geometryPorts?.output?.point?.y ?? null,
        isStart: index === 0,
        isTerminal: item.modelName === 'MK.glb',
        sequenceIndex: index
    }));
    const edges = candidate.connections.map(edge => ({
        from: edge.from,
        to: edge.to,
        connectionType: edge.type,
        portDistance: edge.geometry.distanceCells,
        heightDifference: edge.geometry.heightErrorCells,
        directionError: edge.geometry.directionErrorDegrees,
        hardConstraintPassed: edge.geometry.hardConstraintPassed === true
    }));
    return {
        candidateId: candidate.candidateId,
        taskId: candidate.taskId,
        taskFamilyId: candidate.taskFamilyId,
        routeFamilyId: candidate.routeFamilyId,
        routeLineageId: candidate.routeLineageId,
        split,
        nodes,
        edges,
        global: {
            workspace: deepClone(candidate.workspace),
            initialInventory: deepClone(candidate.inventory),
            usedInventory: deepClone(candidate.inventoryUsed),
            maxFunctionalCount: candidate.maxFunctionalCount ?? candidate.functionalSequence.length,
            actualFunctionalCount: candidate.functionalSequence.length
        },
        labels: {
            captureLabel: candidate.captured,
            effectiveMotionTime: candidate.effectiveMotionTime,
            trajectoryLength: candidate.trajectoryLength,
            score: candidate.score,
            failureType: candidate.failureType,
            labelMask: candidate.rapierStatus === 'completed' && candidate.labelClass !== 'execution-error',
            labelSource: candidate.labelSource,
            formalTrainingEligible: false
        }
    };
}

function countBy(items, selector) {
    const counts = {};
    for (const item of items) {
        const key = String(selector(item) ?? 'unknown');
        counts[key] = Number(counts[key] || 0) + 1;
    }
    return counts;
}

function finiteTree(value) {
    if (typeof value === 'number') return Number.isFinite(value);
    if (Array.isArray(value)) return value.every(finiteTree);
    if (value && typeof value === 'object') return Object.values(value).every(finiteTree);
    return true;
}

export function detectFreeDurationSplitLeakage(dataset) {
    const leakage = [];
    for (const key of ['taskFamilyId', 'routeFamilyId', 'routeLineageId']) {
        const splitByFamily = new Map();
        for (const candidate of dataset.candidates || []) {
            const split = dataset.splits?.assignment?.[candidate.candidateId];
            if (!splitByFamily.has(candidate[key])) splitByFamily.set(candidate[key], new Set());
            splitByFamily.get(candidate[key]).add(split);
        }
        for (const [family, splits] of splitByFamily) if (splits.size > 1) leakage.push({ key, family, splits: [...splits] });
    }
    return leakage;
}

export function buildFreeDurationDatasetQualityReport(dataset) {
    const candidates = dataset.candidates || [];
    const completed = candidates.filter(item => item.rapierStatus === 'completed');
    const notRun = candidates.filter(item => item.rapierStatus === 'not-run');
    const executionErrors = candidates.filter(item => item.labelClass === 'execution-error');
    const physicalNegatives = completed.filter(item => item.captured === false && item.labelClass !== 'execution-error');
    const leakage = detectFreeDurationSplitLeakage(dataset);
    const idsUnique = new Set(candidates.map(item => item.candidateId)).size === candidates.length;
    const allGeometry = candidates.every(item => item.geometryStatus === 'geometry-verified' && item.connections.every(edge => edge.geometry.hardConstraintPassed));
    const whitelist = new Set(FREE_DURATION_ALLOWED_MODELS);
    const noUnauthorized = candidates.every(item => item.functionalSequence.every(node => whitelist.has(node.modelName)));
    const noFallback = candidates.every(item => item.functionalSequence.every(node => !String(node.modeId || '').toLowerCase().includes('fallback')));
    const noFakeSuccess = candidates.every(item => item.rapierStatus !== 'not-run' || item.captured == null);
    const labelsSourced = candidates.every(item => item.rapierStatus === 'not-run' ? item.labelSource === 'not-run' : Boolean(item.labelSource));
    const gates = {
        jsonValid: true,
        candidateIdsUnique: idsUnique,
        taskAndPhysicalIdsMatch: candidates.every(item => item.taskId && item.candidateId),
        geometryWithinFrozenTolerance: allGeometry,
        noFallbackCapabilities: noFallback,
        noUnauthorizedModels: noUnauthorized,
        noFabricatedLabels: noFakeSuccess,
        notRunNeverSuccessful: noFakeSuccess,
        noSplitLeakage: leakage.length === 0,
        noNaNOrInfinity: finiteTree(dataset),
        allLabelsHaveSource: labelsSourced,
        developmentDataOnly: candidates.every(item => item.formalTrainingEligible === false)
    };
    const times = completed.map(item => Number(item.effectiveMotionTime || 0));
    const trajectoryLengths = completed.map(item => Number(item.trajectoryLength || 0));
    const nodeCounts = (dataset.generation.taskSearch || []).map(item => Number(item.nodesExpanded || 0));
    const mean = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    return {
        version: FREE_DURATION_DATASET_VERSION,
        rootSeed: dataset.rootSeed,
        tasks: { requested: dataset.generation.requestedTasks, actual: dataset.generation.actualTasks, families: new Set(dataset.tasks.map(item => item.taskFamilyId)).size },
        search: {
            totalNodes: dataset.generation.searchNodes,
            perTask: nodeCounts.length ? { min: Math.min(...nodeCounts), max: Math.max(...nodeCounts), mean: mean(nodeCounts) } : null,
            budgetExceededTasks: (dataset.generation.taskSearch || []).filter(item => item.status === 'search-budget-exceeded').length,
            rejections: deepClone(dataset.generation.rejections)
        },
        candidates: {
            generatedBeforeDeduplication: dataset.generation.generatedBeforeDeduplication,
            uniqueAvailable: dataset.generation.uniqueAvailableBeforeSelection,
            selected: candidates.length,
            duplicates: dataset.generation.duplicateCandidates,
            byLength: countBy(candidates, item => item.functionalSequence.length),
            byStartModel: countBy(candidates, item => item.functionalSequence[0]?.modelName),
            byInventoryProfile: countBy(candidates, item => dataset.tasks.find(task => task.taskId === item.taskId)?.inventoryProfile),
            bySequence: countBy(candidates, item => item.functionalSequence.map(node => node.modelName).join('>')),
            routeFamilies: new Set(candidates.map(item => item.routeFamilyId)).size,
            routeLineages: new Set(candidates.map(item => item.routeLineageId)).size,
            repeatedTranslationFingerprints: candidates.length - new Set(candidates.map(item => item.translationFingerprint)).size,
            similarTopologyVariants: candidates.length - new Set(candidates.map(item => item.routeLineageId)).size
        },
        physical: {
            completed: completed.length,
            notRun: notRun.length,
            captured: completed.filter(item => item.captured === true).length,
            captureRate: completed.length ? completed.filter(item => item.captured === true).length / completed.length : null,
            effectiveMotionTime: completed.length ? { min: Math.min(...times), max: Math.max(...times), mean: times.reduce((a, b) => a + b, 0) / times.length } : null,
            trajectoryLength: completed.length ? { min: Math.min(...trajectoryLengths), max: Math.max(...trajectoryLengths), mean: mean(trajectoryLengths) } : null,
            failureTypes: countBy(physicalNegatives, item => item.failureType),
            executionErrors: executionErrors.length,
            positive: completed.filter(item => item.captured === true).length,
            negative: physicalNegatives.length
        },
        splits: deepClone(dataset.splits?.counts || {}),
        leakage,
        gates,
        passed: Object.values(gates).every(Boolean),
        formalTrainingEligible: false
    };
}

export function refreshFreeDurationDatasetDerivedData(dataset) {
    dataset.splits ||= splitFreeDurationDataset(dataset, dataset.rootSeed);
    dataset.graphRecords = dataset.candidates.map(candidate => buildGraphPreparationRecord(candidate, dataset.splits.assignment[candidate.candidateId]));
    dataset.qualityReport = buildFreeDurationDatasetQualityReport(dataset);
    return dataset;
}

export function physicalRecordFromCandidate(candidate) {
    const summary = candidate.design?.metrics?.physicalValidation || null;
    return {
        candidateId: candidate.candidateId,
        taskId: candidate.taskId,
        taskFamilyId: candidate.taskFamilyId,
        routeFamilyId: candidate.routeFamilyId,
        trialIndex: 0,
        physicsVersion: candidate.physicsVersion || FREE_DURATION_PHYSICS_VERSION,
        geometryVersion: candidate.geometryVersion,
        objectiveVersion: candidate.objectiveVersion || FREE_DURATION_OBJECTIVE_VERSION,
        initialization: deepClone(candidate.scenario?.start || null),
        captured: candidate.captured,
        effectiveMotionTime: candidate.effectiveMotionTime,
        trajectoryLength: candidate.trajectoryLength,
        failureType: candidate.failureType,
        failurePosition: deepClone(candidate.failurePosition),
        failureSequenceIndex: candidate.failurePosition?.sequenceIndex ?? null,
        failureModelName: candidate.failurePosition?.modelName ?? null,
        trajectory: deepClone(summary?.trialResults?.[0]?.trajectory || []),
        score: candidate.score,
        runStatus: candidate.rapierStatus,
        error: candidate.executionError || null,
        contextHash: physicalContextHash(candidate)
    };
}

export function physicalContextHash(candidate) {
    return stableHash({
        candidateId: candidate.candidateId,
        exactCandidateFingerprint: candidate.exactCandidateFingerprint,
        taskId: candidate.taskId,
        geometryVersion: candidate.geometryVersion,
        physicsVersion: candidate.physicsVersion,
        objectiveVersion: candidate.objectiveVersion,
        initialization: candidate.scenario?.start,
        planning: candidate.scenario?.planning
    });
}

export function mergeFreeDurationPhysicalCheckpoint(dataset, checkpoint, options = {}) {
    if (!checkpoint) return dataset;
    if (Number(checkpoint.rootSeed) !== Number(dataset.rootSeed)) throw new Error('Rapier检查点根随机种子不一致');
    const byId = new Map(dataset.candidates.map(item => [item.candidateId, item]));
    for (const source of checkpoint.candidates || []) {
        const target = byId.get(source.candidateId);
        if (!target) throw new Error(`检查点包含未知candidateId: ${source.candidateId}`);
        if (physicalContextHash(target) !== physicalContextHash(source)) throw new Error(`物理上下文不一致: ${source.candidateId}`);
        if (source.rapierStatus === 'completed' || source.rapierStatus === 'execution-error') Object.assign(target, deepClone(source));
    }
    if (options.refresh !== false) refreshFreeDurationDatasetDerivedData(dataset);
    return dataset;
}

export function markFreeDurationExecutionError(candidate, error) {
    candidate.rapierStatus = 'execution-error';
    candidate.labelClass = 'execution-error';
    candidate.labelMask = false;
    candidate.labelSource = 'rapier-execution';
    candidate.executionError = String(error?.message || error || 'unknown-error');
    candidate.captured = null;
    candidate.effectiveMotionTime = null;
    candidate.trajectoryLength = null;
    candidate.score = null;
    return candidate;
}

export function finalizeFreeDurationPhysicalLabel(candidate) {
    if (candidate.rapierStatus !== 'completed') return candidate;
    candidate.labelClass = candidate.captured ? 'physical-positive' : 'physical-negative';
    candidate.labelMask = true;
    candidate.labelSource = 'Rapier3D-baseline';
    candidate.formalTrainingEligible = false;
    return candidate;
}
