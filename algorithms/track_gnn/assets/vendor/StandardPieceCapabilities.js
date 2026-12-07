export const STANDARD_DIRS = ['right', 'down', 'left', 'up'];

export const STANDARD_ALLOWED_MODELS = new Set([
    '1.glb', '2.glb', '3.glb', '4.glb',
    '5.glb', '6.glb', '7.glb', '8.glb',
    '9.glb', '10.glb', '11.glb', '12.glb',
    'MK.glb'
]);

const PI = Math.PI;
const HALF_PI = Math.PI / 2;

function straight(modelName, routeKey, rotation, lane, priority = 10, options = {}) {
    return {
        type: 'straight',
        modelName,
        routeKey,
        rotation,
        lane,
        priority,
        ...options
    };
}

function curve(modelName, routeKey, rotation, lane, priority = 10, options = {}) {
    return {
        type: 'curve',
        modelName,
        routeKey,
        rotation,
        lane,
        priority,
        ...options
    };
}

function utility(modelName, ability, rotation = 0, lane = 'body', priority = 10, options = {}) {
    return {
        type: 'utility',
        modelName,
        ability,
        rotation,
        lane,
        priority,
        ...options
    };
}

function topCurveCapabilities(modelName, defaultRouteKey, defaultPriority, rotatedPriority) {
    const match = /^curve_(right|down|left|up)_(right|down|left|up)$/.exec(defaultRouteKey);
    if (!match) throw new Error(`无效的 top 弯道默认方向：${defaultRouteKey}`);
    const firstDir = STANDARD_DIRS.indexOf(match[1]);
    const secondDir = STANDARD_DIRS.indexOf(match[2]);
    const rotations = [
        { quarterTurns: 0, angle: 0, priority: defaultPriority },
        { quarterTurns: 1, angle: HALF_PI, priority: rotatedPriority },
        { quarterTurns: 2, angle: PI, priority: rotatedPriority },
        { quarterTurns: -1, angle: -HALF_PI, priority: rotatedPriority }
    ];
    return rotations.map(({ quarterTurns, angle, priority }) => {
        // Positive Three.js Y rotation maps right -> up -> left -> down.
        const rotateDir = dir => (dir - quarterTurns + STANDARD_DIRS.length) % STANDARD_DIRS.length;
        const routeKey = `curve_${STANDARD_DIRS[rotateDir(firstDir)]}_${STANDARD_DIRS[rotateDir(secondDir)]}`;
        return curve(modelName, routeKey, angle, 'top', priority);
    });
}

export const STANDARD_PIECE_CAPABILITIES = {
    '1.glb': [
        utility('1.glb', 'support', 0, 'solid', 1)
    ],

    '2.glb': [
        straight('2.glb', 'straight_right', 0, 'top', 1),
        straight('2.glb', 'straight_left', PI, 'top', 1),
        straight('2.glb', 'straight_down', HALF_PI, 'top', 3),
        straight('2.glb', 'straight_up', -HALF_PI, 'top', 3),
        straight('2.glb', 'straight_right', 0, 'middle', 2),
        straight('2.glb', 'straight_left', PI, 'middle', 2),
        straight('2.glb', 'straight_down', HALF_PI, 'middle', 4),
        straight('2.glb', 'straight_up', -HALF_PI, 'middle', 4)
    ],

    '3.glb': [
        straight('3.glb', 'straight_down', 0, 'top', 1),
        straight('3.glb', 'straight_up', PI, 'top', 1),
        straight('3.glb', 'straight_right', -HALF_PI, 'top', 2),
        straight('3.glb', 'straight_left', HALF_PI, 'top', 2),
        straight('3.glb', 'straight_down', 0, 'middle', 2),
        straight('3.glb', 'straight_up', PI, 'middle', 2),
        straight('3.glb', 'straight_right', -HALF_PI, 'middle', 3),
        straight('3.glb', 'straight_left', HALF_PI, 'middle', 3),
        straight('3.glb', 'straight_down', 0, 'paired-bottom', 6, { requiresLowerTop: true }),
        straight('3.glb', 'straight_up', PI, 'paired-bottom', 6, { requiresLowerTop: true }),
        straight('3.glb', 'straight_right', HALF_PI, 'paired-bottom', 7, { requiresLowerTop: true }),
        straight('3.glb', 'straight_left', -HALF_PI, 'paired-bottom', 7, { requiresLowerTop: true })
    ],

    '4.glb': [
        straight('4.glb', 'straight_right', 0, 'top', 4, { crossing: true }),
        straight('4.glb', 'straight_left', PI, 'top', 4, { crossing: true }),
        straight('4.glb', 'straight_down', HALF_PI, 'top', 4, { crossing: true }),
        straight('4.glb', 'straight_up', -HALF_PI, 'top', 4, { crossing: true }),
        straight('4.glb', 'straight_right', 0, 'middle', 5),
        straight('4.glb', 'straight_left', PI, 'middle', 5),
        straight('4.glb', 'straight_down', HALF_PI, 'middle', 5),
        straight('4.glb', 'straight_up', -HALF_PI, 'middle', 5)
    ],

    '5.glb': [
        ...topCurveCapabilities('5.glb', 'curve_down_right', 1, 4),
        straight('5.glb', 'straight_right', 0, 'middle', 3),
        straight('5.glb', 'straight_left', PI, 'middle', 3),
        straight('5.glb', 'straight_down', HALF_PI, 'middle', 5),
        straight('5.glb', 'straight_up', -HALF_PI, 'middle', 5)
    ],

    '6.glb': [
        ...topCurveCapabilities('6.glb', 'curve_up_right', 1, 4),
        straight('6.glb', 'straight_right', 0, 'middle', 3),
        straight('6.glb', 'straight_left', PI, 'middle', 3),
        straight('6.glb', 'straight_down', HALF_PI, 'middle', 5),
        straight('6.glb', 'straight_up', -HALF_PI, 'middle', 5)
    ],

    '7.glb': [
        ...topCurveCapabilities('7.glb', 'curve_left_down', 1, 4),
        // GLB cross-sections show a second, reversible middle-height curve.
        // It does not move the neighbouring brick down by a complete layer.
        curve('7.glb', 'curve_down_right', 0, 'middle', 2),
        curve('7.glb', 'curve_right_up', -HALF_PI, 'middle', 2),
        curve('7.glb', 'curve_up_left', PI, 'middle', 2),
        curve('7.glb', 'curve_left_down', HALF_PI, 'middle', 2),
        curve('7.glb', 'curve_right_down', 0, 'middle', 3),
        curve('7.glb', 'curve_down_left', -HALF_PI, 'middle', 3),
        curve('7.glb', 'curve_left_up', PI, 'middle', 3),
        curve('7.glb', 'curve_up_right', HALF_PI, 'middle', 3)
    ],

    '8.glb': [
        ...topCurveCapabilities('8.glb', 'curve_down_right', 2, 5),
        curve('8.glb', 'curve_left_down', 0, 'middle', 2),
        curve('8.glb', 'curve_up_left', -HALF_PI, 'middle', 2),
        curve('8.glb', 'curve_right_up', PI, 'middle', 2),
        curve('8.glb', 'curve_down_right', HALF_PI, 'middle', 2),
        curve('8.glb', 'curve_down_left', 0, 'middle', 3),
        curve('8.glb', 'curve_left_up', -HALF_PI, 'middle', 3),
        curve('8.glb', 'curve_up_right', PI, 'middle', 3),
        curve('8.glb', 'curve_right_down', HALF_PI, 'middle', 3)
    ],

    '9.glb': [
        straight('9.glb', 'straight_down', 0, 'top', 4),
        straight('9.glb', 'straight_up', PI, 'top', 4),
        straight('9.glb', 'straight_right', -HALF_PI, 'top', 6),
        straight('9.glb', 'straight_left', HALF_PI, 'top', 6),
        curve('9.glb', 'curve_down_right', 0, 'middle', 2),
        curve('9.glb', 'curve_right_up', -HALF_PI, 'middle', 2),
        curve('9.glb', 'curve_up_left', PI, 'middle', 2),
        curve('9.glb', 'curve_left_down', HALF_PI, 'middle', 2),
        curve('9.glb', 'curve_right_down', 0, 'middle', 3),
        curve('9.glb', 'curve_down_left', -HALF_PI, 'middle', 3),
        curve('9.glb', 'curve_left_up', PI, 'middle', 3),
        curve('9.glb', 'curve_up_right', HALF_PI, 'middle', 3)
    ],

    '10.glb': [
        curve('10.glb', 'curve_left_down', 0, 'middle', 1),
        curve('10.glb', 'curve_up_left', -HALF_PI, 'middle', 1),
        curve('10.glb', 'curve_right_up', PI, 'middle', 1),
        curve('10.glb', 'curve_down_right', HALF_PI, 'middle', 1),
        curve('10.glb', 'curve_down_left', 0, 'middle', 2),
        curve('10.glb', 'curve_left_up', -HALF_PI, 'middle', 2),
        curve('10.glb', 'curve_up_right', PI, 'middle', 2),
        curve('10.glb', 'curve_right_down', HALF_PI, 'middle', 2),
        straight('10.glb', 'straight_down', 0, 'top', 4),
        straight('10.glb', 'straight_up', PI, 'top', 4),
        straight('10.glb', 'straight_right', -HALF_PI, 'top', 6),
        straight('10.glb', 'straight_left', HALF_PI, 'top', 6)
    ],

    '11.glb': [
        utility('11.glb', 'start', 0, 'top-to-middle', 1),
        utility('11.glb', 'drop', 0, 'top-to-middle', 1)
    ],

    '12.glb': [
        utility('12.glb', 'drop', 0, 'top-to-bottom', 1)
    ],

    'MK.glb': [
        utility('MK.glb', 'end', 0, 'catch', 1)
    ]
};

function reverseCurveRouteKey(routeKey) {
    const match = /^curve_(right|down|left|up)_(right|down|left|up)$/.exec(routeKey || '');
    return match ? `curve_${match[2]}_${match[1]}` : null;
}

function expandDirectionalRouteCapabilities(items) {
    return items.flatMap(item => {
        if (item.type !== 'curve' || item.lane !== 'top') return [item];
        const reverseRouteKey = reverseCurveRouteKey(item.routeKey);
        if (!reverseRouteKey || reverseRouteKey === item.routeKey) return [item];
        return [
            item,
            {
                ...item,
                routeKey: reverseRouteKey,
                reverseTraversal: true
            }
        ];
    });
}

export const STANDARD_ROUTE_CAPABILITIES = expandDirectionalRouteCapabilities(
    Object.values(STANDARD_PIECE_CAPABILITIES)
        .flat()
        .filter(item => item.routeKey)
);

export function standardDirName(dir) {
    return STANDARD_DIRS[dir] || 'right';
}

const STANDARD_CANONICAL_CURVES = {
    '3,0': 'curve_up_right',
    '0,3': 'curve_up_right',
    '0,1': 'curve_down_right',
    '1,0': 'curve_down_right',
    '1,2': 'curve_left_down',
    '2,1': 'curve_left_down',
    '2,3': 'curve_left_up',
    '3,2': 'curve_left_up'
};

export function standardRouteKeyForDirs(enterDir, exitDir) {
    if (enterDir === exitDir) return `straight_${standardDirName(exitDir)}`;
    const entryOpening = (enterDir + 2) % 4;
    return STANDARD_CANONICAL_CURVES[`${entryOpening},${exitDir}`] ||
        `curve_${standardDirName(entryOpening)}_${standardDirName(exitDir)}`;
}

export function standardRotationForDir(dir) {
    return ({ 0: 0, 1: -HALF_PI, 2: PI, 3: HALF_PI })[dir] || 0;
}

export function standardCandidatesForRoute(routeKey, options = {}) {
    const laneOrder = options.laneOrder || ['top', 'middle', 'paired-bottom'];
    const laneRank = new Map(laneOrder.map((lane, index) => [lane, index]));
    const allowedLanes = options.allowedLanes ? new Set(options.allowedLanes) : null;
    return STANDARD_ROUTE_CAPABILITIES
        .filter(item => item.routeKey === routeKey)
        .filter(item => !allowedLanes || allowedLanes.has(item.lane))
        .filter(item => !options.excludeVertical || !item.verticalTransition)
        .sort((a, b) => {
            const laneDiff = (laneRank.get(a.lane) ?? 99) - (laneRank.get(b.lane) ?? 99);
            if (laneDiff) return laneDiff;
            return (a.priority || 99) - (b.priority || 99);
        });
}

export function standardUtilityCapability(ability, options = {}) {
    return standardUtilityCapabilities(ability, options)[0] || null;
}

export function standardUtilityCapabilities(ability, options = {}) {
    const laneOrder = options.laneOrder || ['top-to-bottom', 'top-to-middle', 'middle-to-bottom', 'catch', 'solid'];
    const laneRank = new Map(laneOrder.map((lane, index) => [lane, index]));
    return Object.values(STANDARD_PIECE_CAPABILITIES)
        .flat()
        .filter(item => item.ability === ability)
        .sort((a, b) => {
            const laneDiff = (laneRank.get(a.lane) ?? 99) - (laneRank.get(b.lane) ?? 99);
            if (laneDiff) return laneDiff;
            return (a.priority || 99) - (b.priority || 99);
        });
}

export function standardChooseCandidate(routeKey, inventoryState, options = {}) {
    const candidates = standardCandidatesForRoute(routeKey, options);
    if (!candidates.length) return null;
    const hasInventory = inventoryState && typeof inventoryState.available === 'function';
    return candidates.find(item => !hasInventory || inventoryState.available(item.modelName) > 0) || null;
}
