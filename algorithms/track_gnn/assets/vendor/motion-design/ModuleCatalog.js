import {
    STANDARD_PIECE_CAPABILITIES,
    STANDARD_ROUTE_CAPABILITIES
} from '../StandardPieceCapabilities.js';
import {
    dirFromName,
    hashString,
    oppositeDir,
    uniqueBy
} from './Math.js';
import {
    annotateModeGeometry,
    getGeometryCalibration
} from './GeometryCalibration.js';

const HALF_PI = Math.PI / 2;

function rotationForTravelDir(dir) {
    return ({ 0: 0, 1: -HALF_PI, 2: Math.PI, 3: HALF_PI })[dir] || 0;
}

function parseRoute(routeKey) {
    const straight = /^straight_(right|down|left|up)$/.exec(routeKey || '');
    if (straight) {
        const outputDir = dirFromName(straight[1]);
        return {
            inputOpening: oppositeDir(outputDir),
            inputTravelDir: outputDir,
            outputDir,
            outputOpening: outputDir,
            shape: 'straight'
        };
    }
    const curve = /^curve_(right|down|left|up)_(right|down|left|up)$/.exec(routeKey || '');
    if (curve) {
        const inputOpening = dirFromName(curve[1]);
        const outputOpening = dirFromName(curve[2]);
        return {
            inputOpening,
            inputTravelDir: oppositeDir(inputOpening),
            outputDir: outputOpening,
            outputOpening,
            shape: 'curve'
        };
    }
    return null;
}

function laneProperties(lane) {
    const normalized = String(lane || 'top');
    if (normalized === 'middle-to-bottom') {
        return {
            entryLane: 'middle',
            exitLane: 'bottom',
            layerDelta: 0,
            descending: true
        };
    }
    if (normalized === 'bottom-to-middle') {
        return {
            entryLane: 'bottom',
            exitLane: 'middle',
            layerDelta: 0,
            reverseOnly: true
        };
    }
    if (normalized === 'paired-bottom') {
        return {
            entryLane: 'paired-bottom',
            exitLane: 'paired-bottom',
            layerDelta: 0,
            requiresLowerTop: true
        };
    }
    return {
        entryLane: normalized,
        exitLane: normalized,
        layerDelta: 0
    };
}

function modeTiming(item) {
    const lane = String(item.lane || 'top');
    let duration = item.type === 'curve' ? 1.15 : 0.85;
    let retention = item.type === 'curve' ? 0.9 : 0.965;
    let risk = item.type === 'curve' ? 0.006 : 0.002;
    if (lane.includes('middle')) {
        duration += 0.18;
        retention -= 0.025;
        risk += 0.002;
    }
    if (item.verticalTransition) {
        duration += 0.45;
        retention = Math.min(1.08, retention + 0.1);
        risk += 0.002;
    }
    if (item.crossing) risk += 0.004;
    return { duration, retention, risk };
}

function routeCapabilityToMode(item, index) {
    const route = parseRoute(item.routeKey);
    if (!route) return null;
    const lane = laneProperties(item.lane);
    const timing = modeTiming(item);
    return {
        id: `${item.modelName}:${item.routeKey}:${item.lane}:${index}`,
        modelName: item.modelName,
        ability: item.type,
        routeKey: item.routeKey,
        transferType: 'contact',
        inputOpening: route.inputOpening,
        inputTravelDir: route.inputTravelDir,
        outputDir: route.outputDir,
        outputOpening: route.outputOpening,
        rotation: Number(item.rotation || 0),
        entryLane: lane.entryLane,
        exitLane: lane.exitLane,
        layerDelta: lane.layerDelta,
        estimatedDuration: timing.duration,
        speedRetention: timing.retention,
        baseRisk: timing.risk,
        captureRadiusCells: item.type === 'curve' ? 0.34 : 0.27,
        maxEntrySpeed: item.type === 'curve' ? 6.2 : 8.5,
        minEntrySpeed: 0.03,
        maxEntryAngleDeg: item.type === 'curve' ? 34 : 24,
        crossing: item.crossing === true,
        requiresLowerTop: item.requiresLowerTop === true || lane.requiresLowerTop === true,
        verticalTransition: item.verticalTransition === true,
        reverseOnly: lane.reverseOnly === true,
        stateBefore: 'ready',
        stateAfter: 'ready'
    };
}

function utilityModes(modelName) {
    const modes = [];
    if (modelName === '1.glb') return modes;
    if (modelName === '11.glb') {
        for (let dir = 0; dir < 4; dir++) {
            modes.push({
                id: `11.glb:start:${dir}`,
                modelName,
                ability: 'start',
                transferType: 'contact',
                inputOpening: null,
                inputTravelDir: null,
                outputDir: dir,
                outputOpening: dir,
                rotation: rotationForTravelDir(dir),
                entryLane: 'initialization',
                exitLane: 'middle',
                layerDelta: 0,
                estimatedDuration: 0.75,
                // This is a planner initialization convention, not evidence
                // that the real part actively accelerates the ball.
                speedRetention: 1,
                baseRisk: 0.002,
                captureRadiusCells: 0,
                minEntrySpeed: 0,
                maxEntrySpeed: 10,
                maxEntryAngleDeg: 90,
                stateBefore: 'armed',
                stateAfter: 'released'
            });
            modes.push({
                id: `11.glb:drop:${dir}`,
                modelName,
                ability: 'drop',
                transferType: 'contact',
                inputOpening: oppositeDir(dir),
                inputTravelDir: dir,
                outputDir: dir,
                outputOpening: dir,
                rotation: rotationForTravelDir(dir),
                entryLane: 'top',
                exitLane: 'middle',
                // The ball drops inside 11.glb.  The neighbouring brick keeps
                // the same base layer and must expose a middle-height input.
                layerDelta: 0,
                estimatedDuration: 1.35,
                speedRetention: 1.13,
                baseRisk: 0.006,
                captureRadiusCells: 0.3,
                minEntrySpeed: 0.03,
                maxEntrySpeed: 8,
                maxEntryAngleDeg: 28,
                verticalTransition: true,
                stateBefore: 'ready',
                stateAfter: 'ready'
            });
        }
    }
    if (modelName === '12.glb') {
        for (let dir = 0; dir < 4; dir++) {
            modes.push({
                id: `12.glb:release:${dir}`,
                modelName,
                ability: 'release',
                transferType: 'flight',
                inputOpening: oppositeDir(dir),
                inputTravelDir: dir,
                outputDir: dir,
                outputOpening: dir,
                rotation: rotationForTravelDir(dir),
                entryLane: 'top',
                exitLane: 'release',
                layerDelta: -1,
                estimatedDuration: 1.05,
                // Rapier/GLB calibration: the passive release geometry loses
                // roughly one third of horizontal speed during contact.
                speedRetention: 0.68,
                launchMode: 'passive',
                baseRisk: 0.008,
                captureRadiusCells: 0.26,
                minEntrySpeed: 0.03,
                maxEntrySpeed: 8,
                maxEntryAngleDeg: 30,
                releasesBall: true,
                stateBefore: 'ready',
                stateAfter: 'released'
            });
        }
    }
    if (modelName === 'MK.glb') {
        for (let dir = 0; dir < 4; dir++) {
            modes.push({
                id: `MK.glb:catch:${dir}`,
                modelName,
                ability: 'end',
                transferType: 'capture',
                inputOpening: oppositeDir(dir),
                inputTravelDir: dir,
                outputDir: null,
                outputOpening: null,
                rotation: rotationForTravelDir(dir),
                entryLane: 'catch',
                exitLane: 'terminal',
                layerDelta: 0,
                estimatedDuration: 0.45,
                speedRetention: 0,
                baseRisk: 0.002,
                captureRadiusCells: 0.44,
                minEntrySpeed: 0,
                maxEntrySpeed: 9,
                maxEntryAngleDeg: 55,
                terminal: true,
                stateBefore: 'ready',
                stateAfter: 'captured'
            });
        }
    }
    return modes;
}

function defaultMetadata(modelName) {
    const numeric = Number.parseInt(modelName, 10);
    const support = modelName === '1.glb';
    const terminal = modelName === 'MK.glb';
    const release = modelName === '12.glb';
    const start = modelName === '11.glb';
    return {
        modelName,
        typeId: Number.isFinite(numeric) ? numeric / 16 : terminal ? 0.95 : 0.8,
        displayPath: `assets/models/edited/${modelName}`,
        collisionPath: `assets/models/edited/${modelName}`,
        sizeCells: { x: 1, y: 1, z: 1 },
        mass: 1,
        friction: 0.2,
        restitution: 0.02,
        support,
        functional: !support,
        terminal,
        start,
        release,
        dynamic: false,
        triggerType: 'none',
        stateDimension: 1,
        geometrySignature: hashString(modelName) / 4294967295
    };
}

function normalizeCustomModule(raw) {
    if (!raw || !raw.modelName) throw new Error('自定义积木缺少 modelName');
    const metadata = {
        ...defaultMetadata(String(raw.modelName)),
        ...raw,
        modelName: String(raw.modelName)
    };
    metadata.modes = (raw.modes || []).map((mode, index) => ({
        id: mode.id || `${metadata.modelName}:custom:${index}`,
        modelName: metadata.modelName,
        ability: mode.ability || 'custom',
        transferType: mode.transferType || 'contact',
        inputOpening: mode.inputOpening == null ? null : Number(mode.inputOpening),
        inputTravelDir: mode.inputTravelDir == null ? null : Number(mode.inputTravelDir),
        outputDir: mode.outputDir == null ? null : Number(mode.outputDir),
        outputOpening: mode.outputOpening == null ? null : Number(mode.outputOpening),
        rotation: Number(mode.rotation || 0),
        entryLane: mode.entryLane || 'top',
        exitLane: mode.exitLane || 'top',
        layerDelta: Number(mode.layerDelta || 0),
        estimatedDuration: Number(mode.estimatedDuration || 1),
        speedRetention: Number(mode.speedRetention ?? 0.95),
        baseRisk: Number(mode.baseRisk || 0.05),
        captureRadiusCells: Number(mode.captureRadiusCells || 0.3),
        minEntrySpeed: Number(mode.minEntrySpeed || 0),
        maxEntrySpeed: Number(mode.maxEntrySpeed || 8),
        maxEntryAngleDeg: Number(mode.maxEntryAngleDeg || 45),
        stateBefore: mode.stateBefore || 'ready',
        stateAfter: mode.stateAfter || 'ready',
        triggerType: mode.triggerType || metadata.triggerType || 'none',
        triggerRule: mode.triggerRule || null,
        terminal: mode.terminal === true,
        releasesBall: mode.releasesBall === true,
        reverseOnly: mode.reverseOnly === true
    }));
    return metadata;
}

export class ModuleCatalog {
    constructor(options = {}) {
        this.modules = new Map();
        const routeCapabilities = Array.isArray(STANDARD_ROUTE_CAPABILITIES)
            ? STANDARD_ROUTE_CAPABILITIES
            : Object.values(STANDARD_PIECE_CAPABILITIES || {}).flat();
        const standardNames = Array.from(new Set([
            ...Object.keys(STANDARD_PIECE_CAPABILITIES || {}),
            ...Array.from({ length: 12 }, (_, index) => `${index + 1}.glb`),
            'MK.glb'
        ]));
        for (const modelName of standardNames) {
            const metadata = defaultMetadata(modelName);
            const routeModes = routeCapabilities
                .filter(item => item && item.modelName === modelName)
                .map(routeCapabilityToMode)
                .filter(Boolean);
            const modes = uniqueBy(
                routeModes.concat(utilityModes(modelName)),
                item => `${item.id}:${item.rotation}`
            );
            // 5.4.3: never invent a capability to fill a route-table gap.  The
            // retained modes are annotated against the versioned GLB whitelist;
            // strict geometry planning can then reject every unverified mode.
            metadata.geometryCalibration = getGeometryCalibration(modelName);
            metadata.modes = modes.map(mode => annotateModeGeometry(modelName, mode));
            this.modules.set(modelName, metadata);
        }
        for (const raw of options.customModules || []) {
            const module = normalizeCustomModule(raw);
            this.modules.set(module.modelName, module);
        }
    }

    get(modelName) {
        return this.modules.get(String(modelName)) || null;
    }

    has(modelName) {
        return this.modules.has(String(modelName));
    }

    list() {
        return Array.from(this.modules.values());
    }

    listFunctional() {
        return this.list().filter(module => module.functional);
    }

    modesFor(modelName, predicate = null) {
        const module = this.get(modelName);
        if (!module) return [];
        const modes = module.modes || [];
        return predicate ? modes.filter(predicate) : [...modes];
    }

    startModes(modelName = '11.glb') {
        const declared = this.modesFor(modelName, mode => mode.ability === 'start');
        if (declared.length) return declared;
        // Ball initialization is an experiment/scenario boundary condition,
        // not a hidden launcher ability of the brick. A verified passive track
        // may therefore be selected explicitly as the first track without
        // mutating its calibrated ability.
        return this.modesFor(modelName, mode =>
            mode.geometryStatus === 'verified' &&
            mode.transferType === 'contact' &&
            mode.terminal !== true &&
            mode.outputDir != null
        );
    }

    terminalModes(modelName = 'MK.glb') {
        return this.modesFor(modelName, mode => mode.terminal === true || mode.ability === 'end');
    }

    contactModes(modelName, inputTravelDir, options = {}) {
        return this.modesFor(modelName, mode => {
            if (mode.terminal) return false;
            if (mode.inputTravelDir !== inputTravelDir) return false;
            if (mode.reverseOnly && !options.allowReverseTransitions) return false;
            return mode.transferType === 'contact' || mode.transferType === 'trigger';
        });
    }

    captureModes(modelName, inputTravelDir = null) {
        return this.modesFor(modelName, mode => {
            if (inputTravelDir != null && mode.inputTravelDir != null && mode.inputTravelDir !== inputTravelDir) return false;
            return mode.captureRadiusCells > 0 || mode.transferType === 'capture';
        });
    }

    normalizeInventory(rawInventory = {}) {
        const normalized = {};
        for (const [key, value] of Object.entries(rawInventory || {})) {
            const modelName = String(key).replace(/^glb:/, '');
            if (!this.has(modelName)) throw new Error(`库存包含未定义积木 ${modelName}`);
            const count = typeof value === 'object'
                ? Number(value.count ?? value.total ?? value.available ?? 0)
                : Number(value);
            if (!Number.isInteger(count) || count < 0) throw new Error(`库存数量无效 ${modelName}`);
            normalized[modelName] = count;
        }
        for (const module of this.list()) {
            if (normalized[module.modelName] == null) normalized[module.modelName] = 0;
        }
        return normalized;
    }

    expandInstances(inventory) {
        const instances = [];
        for (const [modelName, count] of Object.entries(this.normalizeInventory(inventory))) {
            const module = this.get(modelName);
            for (let index = 0; index < count; index++) {
                instances.push({
                    instanceId: `${modelName}#${index + 1}`,
                    modelName,
                    module
                });
            }
        }
        return instances;
    }

    describe() {
        return this.list().map(module => ({
            modelName: module.modelName,
            functional: module.functional,
            support: module.support,
            dynamic: module.dynamic,
            modeCount: module.modes.length
        }));
    }
}

export function createStandardModuleCatalog(options = {}) {
    return new ModuleCatalog(options);
}
