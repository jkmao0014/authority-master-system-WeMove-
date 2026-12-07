import { clamp, deepClone, dirFromName } from './Math.js';

export const DEFAULT_MOTION_DESIGN_SCENARIO = Object.freeze({
    version: 1,
    name: '基础直线示例',
    workspace: {
        gridCount: 6,
        minLayer: 0,
        maxLayer: 2,
        maxFootprintCells: 36,
        supportModelName: '1.glb'
    },
    start: {
        modelName: '11.glb',
        position: { col: 1, row: 1, layer: 0 },
        direction: 0,
        initialSpeedCells: 0.55,
        initialVerticalSpeedCells: 0
    },
    end: {
        modelName: 'MK.glb',
        position: { col: 3, row: 1, layer: 0 },
        direction: 0
    },
    inventory: {
        '1.glb': 0,
        '2.glb': 1,
        '3.glb': 0,
        '4.glb': 0,
        '5.glb': 0,
        '6.glb': 0,
        '7.glb': 0,
        '8.glb': 0,
        '9.glb': 0,
        '10.glb': 0,
        '11.glb': 1,
        '12.glb': 0,
        'MK.glb': 1
    },
    ball: {
        gravityCells: -1.2,
        radiusCells: 0.165,
        mass: 0.02,
        friction: 0.2,
        restitution: 0.02,
        linearDamping: 0.0005,
        angularDamping: 0.04
    },
    perturbation: {
        releasePositionCells: 0.025,
        releaseSpeedRatio: 0.035,
        ballRadiusRatio: 0.015,
        frictionRatio: 0.08,
        restitutionRange: 0.015,
        blockPositionCells: 0.008,
        blockYawDeg: 0.55
    },
    planning: {
        referenceMode: 'guided',
        geometryValidationMode: 'diagnostic',
        requireAllFunctionalUsed: true,
        inventoryRedundancyRatio: 0,
        beamWidth: 16,
        maxNodes: 1000,
        actionLimitPerState: 32,
        allowFlight: false,
        allowReverseTransitions: false,
        maxFlightCells: 4,
        successThreshold: 0.8,
        beta: 0.35,
        lowQuantile: 0.1,
        robustTrials: 2,
        maxSimulationTime: 90,
        maxStallTime: 5,
        strictVisitOrder: true,
        gnnWeight: 0.42,
        proxyWeight: 0.58,
        seed: 20260810,
        seedSequences: [
            ['2.glb']
        ]
    },
    objective: {
        completionWeight: 5,
        successWeight: 4,
        timeWeight: 1,
        variancePenalty: 0.35,
        riskPenalty: 2.5,
        supportPenalty: 0.015
    },
    customModules: []
});

function mergeObjects(base, override) {
    if (override == null) return deepClone(base);
    if (Array.isArray(base) || Array.isArray(override)) return deepClone(override);
    if (typeof base !== 'object' || typeof override !== 'object') return deepClone(override);
    const result = deepClone(base);
    for (const [key, value] of Object.entries(override)) {
        if (value && typeof value === 'object' && !Array.isArray(value) &&
            result[key] && typeof result[key] === 'object' && !Array.isArray(result[key])) {
            result[key] = mergeObjects(result[key], value);
        } else {
            result[key] = deepClone(value);
        }
    }
    return result;
}

function normalizePosition(position, label, workspace) {
    const result = {
        col: Number(position?.col ?? position?.x),
        row: Number(position?.row ?? position?.z ?? position?.y),
        layer: Number(position?.layer ?? 0)
    };
    if (!Number.isInteger(result.col) || !Number.isInteger(result.row) || !Number.isInteger(result.layer)) {
        throw new Error(`${label}坐标必须是整数`);
    }
    if (result.col < 0 || result.row < 0 || result.col >= workspace.gridCount || result.row >= workspace.gridCount) {
        throw new Error(`${label}超出工作空间`);
    }
    if (result.layer < workspace.minLayer || result.layer > workspace.maxLayer) {
        throw new Error(`${label}超出层高范围`);
    }
    return result;
}

function normalizeDirection(value, label) {
    const dir = typeof value === 'string' ? dirFromName(value) : Number(value);
    if (!Number.isInteger(dir) || dir < 0 || dir > 3) throw new Error(`${label}方向必须是 0 到 3`);
    return dir;
}

export function normalizeMotionDesignScenario(raw = {}) {
    const scenario = mergeObjects(DEFAULT_MOTION_DESIGN_SCENARIO, raw || {});
    if (Object.prototype.hasOwnProperty.call(raw || {}, 'inventory')) {
        scenario.inventory = deepClone(raw.inventory || {});
    }
    scenario.version = Number(scenario.version || 1);
    scenario.workspace.gridCount = Number(scenario.workspace.gridCount || 12);
    scenario.workspace.minLayer = Number(scenario.workspace.minLayer || 0);
    scenario.workspace.maxLayer = Number(scenario.workspace.maxLayer || 0);
    scenario.workspace.maxFootprintCells = Number(
        scenario.workspace.maxFootprintCells || scenario.workspace.gridCount * scenario.workspace.gridCount
    );
    if (!Number.isInteger(scenario.workspace.gridCount) || scenario.workspace.gridCount < 3) {
        throw new Error('gridCount 必须是不小于 3 的整数');
    }
    if (!Number.isInteger(scenario.workspace.minLayer) || !Number.isInteger(scenario.workspace.maxLayer) ||
        scenario.workspace.maxLayer < scenario.workspace.minLayer) {
        throw new Error('层高范围无效');
    }
    scenario.start.position = normalizePosition(scenario.start.position, '起点', scenario.workspace);
    scenario.end.position = normalizePosition(scenario.end.position, '终点', scenario.workspace);
    scenario.start.direction = normalizeDirection(scenario.start.direction, '起点');
    scenario.end.direction = normalizeDirection(scenario.end.direction, '终点');
    scenario.start.modelName = String(scenario.start.modelName || '11.glb');
    scenario.end.modelName = String(scenario.end.modelName || 'MK.glb');

    scenario.ball.radiusCells = Number(scenario.ball.radiusCells || 0.165);
    scenario.ball.gravityCells = Number(scenario.ball.gravityCells ?? -1.2);
    scenario.ball.mass = Number(scenario.ball.mass || 0.02);
    scenario.ball.friction = clamp(Number(scenario.ball.friction ?? 0.2), 0, 2);
    scenario.ball.restitution = clamp(Number(scenario.ball.restitution ?? 0.02), 0, 1);
    scenario.ball.linearDamping = Math.max(0, Number(scenario.ball.linearDamping || 0));
    scenario.ball.angularDamping = Math.max(0, Number(scenario.ball.angularDamping || 0));
    if (!(scenario.ball.radiusCells > 0 && scenario.ball.radiusCells < 0.5)) {
        throw new Error('滚珠半径必须大于 0 且小于半格');
    }
    if (!Number.isFinite(scenario.ball.gravityCells) || scenario.ball.gravityCells >= 0) {
        throw new Error('滚珠重力必须是负数');
    }

    const planning = scenario.planning;
    planning.referenceMode = String(planning.referenceMode || 'guided');
    if (!['guided', 'hidden-oracle', 'unguided'].includes(planning.referenceMode)) {
        throw new Error('referenceMode 必须是 guided、hidden-oracle 或 unguided');
    }
    planning.geometryValidationMode = String(planning.geometryValidationMode || 'diagnostic');
    if (!['off', 'diagnostic', 'strict'].includes(planning.geometryValidationMode)) {
        throw new Error('geometryValidationMode 必须是 off、diagnostic 或 strict');
    }
    planning.requireAllFunctionalUsed = planning.requireAllFunctionalUsed !== false;
    planning.inventoryRedundancyRatio = clamp(Number(planning.inventoryRedundancyRatio || 0), 0, 2);
    planning.beamWidth = Math.max(1, Math.floor(Number(planning.beamWidth || 64)));
    planning.maxNodes = Math.max(planning.beamWidth, Math.floor(Number(planning.maxNodes || 50000)));
    planning.actionLimitPerState = Math.max(4, Math.floor(Number(planning.actionLimitPerState || 96)));
    planning.maxFlightCells = Math.max(1, Number(planning.maxFlightCells || 4));
    planning.maxFlightLayerDrop = planning.maxFlightLayerDrop == null
        ? null
        : Math.max(1, Math.floor(Number(planning.maxFlightLayerDrop)));
    planning.requireLevelFlightReceiver = planning.requireLevelFlightReceiver === true;
    planning.requireStraightFlightReceiver = planning.requireStraightFlightReceiver === true;
    planning.successThreshold = clamp(Number(planning.successThreshold ?? 0.9), 0, 1);
    planning.beta = Math.max(0, Number(planning.beta || 0));
    planning.lowQuantile = clamp(Number(planning.lowQuantile ?? 0.1), 0, 1);
    planning.robustTrials = Math.max(1, Math.floor(Number(planning.robustTrials || 12)));
    planning.maxSimulationTime = Math.max(1, Number(planning.maxSimulationTime || 90));
    planning.maxStallTime = Math.max(0.25, Number(planning.maxStallTime || 5));
    planning.seed = Number(planning.seed || 1) >>> 0;
    planning.seedSequences = Array.isArray(planning.seedSequences)
        ? planning.seedSequences.map(sequence => sequence.map(String))
        : [];

    scenario.customModules = Array.isArray(scenario.customModules) ? scenario.customModules : [];
    scenario.inventory = Object.fromEntries(Object.entries(scenario.inventory || {}).map(([key, value]) => {
        const count = typeof value === 'object'
            ? Number(value.count ?? value.total ?? value.available ?? 0)
            : Number(value);
        if (!Number.isInteger(count) || count < 0) throw new Error(`库存数量无效 ${key}`);
        return [String(key).replace(/^glb:/, ''), count];
    }));
    return scenario;
}

export function createPlannerScenario(raw = {}) {
    const scenario = normalizeMotionDesignScenario(raw);
    const mode = scenario.planning.referenceMode;
    if (mode !== 'guided') scenario.planning.seedSequences = [];
    if (scenario.generator && mode !== 'guided') {
        delete scenario.generator.expectedFunctionalSequence;
        delete scenario.generator.expectedPlacements;
        delete scenario.generator.expectedEdgeTypes;
        delete scenario.generator.hiddenOracle;
    }
    if (mode === 'unguided') delete scenario.generator;
    return scenario;
}

export function validateMotionDesignScenario(scenario, catalog) {
    const errors = [];
    if (!catalog.has(scenario.start.modelName)) errors.push(`起点积木未定义 ${scenario.start.modelName}`);
    if (!catalog.has(scenario.end.modelName)) errors.push(`终点积木未定义 ${scenario.end.modelName}`);
    for (const modelName of Object.keys(scenario.inventory)) {
        if (!catalog.has(modelName)) errors.push(`库存积木未定义 ${modelName}`);
    }
    if ((scenario.inventory[scenario.start.modelName] || 0) < 1) errors.push('起点库存不足');
    if ((scenario.inventory[scenario.end.modelName] || 0) < 1) errors.push('终点库存不足');
    if (scenario.start.position.col === scenario.end.position.col &&
        scenario.start.position.row === scenario.end.position.row &&
        scenario.start.position.layer === scenario.end.position.layer) {
        errors.push('起点与终点不能占用同一格');
    }
    if (!catalog.startModes(scenario.start.modelName).length) errors.push('起点积木没有 start 模式');
    if (!catalog.terminalModes(scenario.end.modelName).length) errors.push('终点积木没有 catch 模式');
    return { ok: errors.length === 0, errors };
}

export function scenarioToEditableJson(scenario = DEFAULT_MOTION_DESIGN_SCENARIO) {
    return JSON.stringify(scenario, null, 2);
}
