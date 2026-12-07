import { oppositeDir } from './Math.js';

export const GLB_GEOMETRY_CALIBRATION_VERSION = '5.4.3-v4-full-static-port-calibration';
export const GLB_CELL_SIZE = 48;

export const CALIBRATION_STATUS = Object.freeze({
    VERIFIED: 'verified',
    PENDING: 'pending-human-confirmation',
    PENDING_DYNAMIC: 'pending-dynamic-validation',
    DISABLED: 'disabled'
});

// Port heights are GLB-local values divided by the 48-unit cell size.  A port
// is only listed as verified when the boundary groove can be identified from
// the mesh itself.  Ambiguous multi-level pieces deliberately remain pending.
const TOP_TRACK_HEIGHT = 33.5 / GLB_CELL_SIZE;
const MIDDLE_TUNNEL_HEIGHT = 14.5 / GLB_CELL_SIZE;
const LOW_RELEASE_HEIGHT = 2.5 / GLB_CELL_SIZE;
const REALITY_PHOTO_EVIDENCE = Object.freeze({
    source: '积木照片.docx',
    sha256: 'edac409eacd9e4ce955fbdf3116dfc6858517cc4147b8b2be2b40f276e304b53',
    gridMillimeters: 10,
    reviewedAt: '2026-08-28'
});
const DYNAMIC_VIDEO_CONFIRMATION = Object.freeze({
    reviewedAt: '2026-08-28',
    confirmationType: 'user-confirmed-reality-to-virtual-behavior-match',
    originalFilesRetained: false,
    originalHashAvailable: false,
    sourceRetentionNote: 'The WeChat RWTemp originals expired after visual review; filenames and observed durations are retained without inventing hashes.'
});
const USER_GLB_EQUIVALENCE_CONFIRMATION = Object.freeze({
    reviewedAt: '2026-08-29',
    confirmationType: 'owner-attested-reality-piece-geometry-matches-project-glb',
    models: Object.freeze(['3.glb', '6.glb', '7.glb', '8.glb', '9.glb', '10.glb']),
    scope: 'shape-and-track-topology',
    limitation: 'This confirms reality-to-GLB identity. Static ports still come from GLB boundary geometry; rolling dynamics remain a later validation task.'
});

const MODEL_RECORDS = Object.freeze({
    '1.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['support'],
        ports: [],
        note: 'Closed 48x48x48 support cube; no motion port.'
    },
    '2.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['straight-top'],
        trackHeight: TOP_TRACK_HEIGHT,
        verifiedMode: mode => mode?.ability === 'straight' && mode?.entryLane === 'top' &&
            mode?.exitLane === 'top' && mode?.inputTravelDir === mode?.outputDir,
        note: 'Mesh boundary sections show one continuous top groove through opposite faces.'
    },
    '3.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['straight-top', 'straight-middle', 'paired-lower-channel-pending-dynamic'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopOpenings: [3, 1],
            zeroDegreeMiddleOpenings: [3, 1],
            lowerCrossOpenings: [2, 0],
            independentChannels: true,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            const straight = mode?.ability === 'straight' && mode?.inputTravelDir === mode?.outputDir;
            if (straight && mode?.entryLane === 'top' && mode?.exitLane === 'top') {
                return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            }
            if (straight && mode?.entryLane === 'middle' && mode?.exitLane === 'middle') {
                return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            }
            if (mode?.entryLane === 'paired-bottom' || mode?.exitLane === 'paired-bottom') {
                return { status: CALIBRATION_STATUS.PENDING_DYNAMIC, reason: 'paired-lower-channel-requires-dynamic-neighbour-validation' };
            }
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'GLB boundary sections plus owner reality-equivalence confirmation verify independent top and middle straight passages. The additional low cross passage remains available only as pending dynamic capability.'
    },
    '4.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['crossing-top'],
        trackHeight: TOP_TRACK_HEIGHT,
        verifiedMode: mode => mode?.ability === 'straight' && mode?.entryLane === 'top' &&
            mode?.exitLane === 'top' && mode?.inputTravelDir === mode?.outputDir,
        note: 'Mesh shows equal-height top grooves on both X and Z face pairs.'
    },
    '5.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['curve-top', 'straight-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: { ...REALITY_PHOTO_EVIDENCE, pages: [1, 2] },
        observedGeometry: {
            zeroDegreeTopCurveOpenings: [1, 0],
            zeroDegreeMiddleTunnelOpenings: [2, 0],
            independentChannels: true,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            const topCurve = mode?.ability === 'curve' && mode?.entryLane === 'top' && mode?.exitLane === 'top' &&
                mode?.inputOpening != null && mode?.outputOpening != null &&
                oppositeDir(mode.inputOpening) !== mode.outputOpening && mode.inputOpening !== mode.outputOpening;
            if (topCurve) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            const middleStraight = mode?.ability === 'straight' && mode?.entryLane === 'middle' && mode?.exitLane === 'middle' &&
                mode?.inputTravelDir === mode?.outputDir;
            if (middleStraight) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-verified-reality-geometry-whitelist' };
        },
        note: 'Reality photos and GLB jointly confirm an independent top quarter-turn and a lower opposite-face tunnel; both are passive and support four quarter-turn rotations.'
    },
    '6.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['curve-top', 'straight-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopCurveOpenings: [3, 0],
            zeroDegreeMiddleTunnelOpenings: [2, 0],
            independentChannels: true,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            if (isQuarterCurve(mode, 'top')) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            if (isStraightLane(mode, 'middle')) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'GLB boundary geometry and owner reality-equivalence confirmation verify an independent top curve and middle opposite-face tunnel.'
    },
    '7.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['curve-top', 'curve-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopCurveOpenings: [2, 1],
            zeroDegreeMiddleCurveOpenings: [1, 0],
            fullLayerTransition: false,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            if (isQuarterCurve(mode, 'top')) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            if (isQuarterCurve(mode, 'middle')) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'The former full-layer vertical-transition abstraction was incorrect: GLB boundary openings define separate top- and middle-height curves in the same brick base layer.'
    },
    '8.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['curve-top', 'curve-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopCurveOpenings: [0, 1],
            zeroDegreeMiddleCurveOpenings: [2, 1],
            fullLayerTransition: false,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            if (isQuarterCurve(mode, 'top')) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            if (isQuarterCurve(mode, 'middle')) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'GLB boundary openings verify mirrored top and middle curves; neither moves the neighbouring brick down a full layer.'
    },
    '9.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['straight-top', 'curve-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopStraightOpenings: [3, 1],
            zeroDegreeMiddleCurveOpenings: [1, 0],
            fullLayerTransition: false,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            if (isStraightLane(mode, 'top')) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            if (isQuarterCurve(mode, 'middle')) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'GLB geometry verifies a top straight and an independent middle curve; the old middle-to-bottom full-layer transition label is removed.'
    },
    '10.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['straight-top', 'curve-middle'],
        trackHeights: { top: TOP_TRACK_HEIGHT, middle: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: USER_GLB_EQUIVALENCE_CONFIRMATION,
        observedGeometry: {
            zeroDegreeTopStraightOpenings: [3, 1],
            zeroDegreeMiddleCurveOpenings: [2, 1],
            fullLayerTransition: false,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            if (isStraightLane(mode, 'top')) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, TOP_TRACK_HEIGHT);
            if (isQuarterCurve(mode, 'middle')) return contactModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-glb-static-port-whitelist' };
        },
        note: 'The GLB root transform is accounted for by the explicit route rotations. Static top straight and middle curve modes are now port-calibrated.'
    },
    '11.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['four-top-inlets-confirmed', 'middle-side-opening-confirmed', 'drop-top-to-middle-verified', 'start-static-output-verified'],
        trackHeights: { top: TOP_TRACK_HEIGHT, sideOpening: MIDDLE_TUNNEL_HEIGHT },
        realPieceEvidence: { ...REALITY_PHOTO_EVIDENCE, pages: [3, 4, 5] },
        operationVideoEvidence: {
            ...DYNAMIC_VIDEO_CONFIRMATION,
            fileName: '0701aab559d9dfb2431f9e57071250b2.mp4',
            observedDurationSeconds: 1.393197,
            demonstratedRoute: ['2.glb', '11.glb', '5.glb'],
            demonstratedBehavior: 'top entry to central well, lower side exit, then aligned 5.glb middle tunnel'
        },
        observedGeometry: {
            zeroDegreeTopOpenings: [0, 1, 2, 3],
            zeroDegreeSideOpening: 0,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            const demonstratedDrop = mode?.ability === 'drop' && mode?.entryLane === 'top' && mode?.exitLane === 'middle' &&
                mode?.inputOpening != null && mode?.outputOpening != null;
            if (demonstratedDrop) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, MIDDLE_TUNNEL_HEIGHT);
            if (mode?.ability === 'start') {
                return startModeCalibration(mode, MIDDLE_TUNNEL_HEIGHT);
            }
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-verified-dynamic-evidence-whitelist' };
        },
        rejectedOrPendingClaims: [
            'Start placement, release method and initial speed remain physics-calibration quantities; geometry verification only establishes the middle-height output.',
            'The former catalog layerDelta=-1 abstraction was not a measured port coordinate and has been removed.'
        ],
        note: 'Reality evidence verifies top-entry to middle-side-output transfer. Start is an initialization convention at the confirmed internal track and output, not a claimed active launcher.'
    },
    '12.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['four-top-inlets-confirmed', 'low-side-opening-confirmed', 'flight-release-verified'],
        trackHeights: { top: TOP_TRACK_HEIGHT, sideOpening: LOW_RELEASE_HEIGHT },
        realPieceEvidence: { ...REALITY_PHOTO_EVIDENCE, pages: [5, 6, 7] },
        operationVideoEvidence: {
            ...DYNAMIC_VIDEO_CONFIRMATION,
            fileName: 'ec194e9e014aa13d4f948c1baa5b291c.mp4',
            observedDurationSeconds: 8.405623,
            demonstratedRoute: ['2.glb', '12.glb', 'free-flight'],
            demonstratedBehavior: 'top entry followed by low side release and free flight'
        },
        observedGeometry: {
            zeroDegreeTopOpenings: [0, 1, 2, 3],
            zeroDegreeSideOpening: 0,
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            const release = mode?.ability === 'release' && mode?.transferType === 'flight' &&
                mode?.entryLane === 'top' && mode?.exitLane === 'release' &&
                mode?.inputOpening != null && mode?.outputOpening != null;
            if (release) return contactModeCalibration(mode, TOP_TRACK_HEIGHT, LOW_RELEASE_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-verified-dynamic-evidence-whitelist' };
        },
        rejectedOrPendingClaims: [
            'Exact launch speed, ball-center release point and landing distribution remain physics-calibration quantities, not geometry claims.'
        ],
        note: 'Reality photos, reviewed operation video and explicit user confirmation verify top entry followed by low side free-flight release. Numerical flight parameters remain unfrozen.'
    },
    'MK.glb': {
        status: CALIBRATION_STATUS.VERIFIED,
        abilities: ['four-top-entry-cavity-confirmed', 'terminal-capture-verified'],
        trackHeights: { top: TOP_TRACK_HEIGHT },
        realPieceEvidence: { ...REALITY_PHOTO_EVIDENCE, pages: [8, 9] },
        operationVideoEvidence: {
            ...DYNAMIC_VIDEO_CONFIRMATION,
            fileName: '33bab03027a9a180c263921b96710631.mp4',
            observedDurationSeconds: 2.716735,
            demonstratedRoute: ['2.glb', '2.glb', 'MK.glb'],
            demonstratedBehavior: 'top-track entry into terminal cavity followed by retention for the remainder of the clip'
        },
        observedGeometry: {
            zeroDegreeTopOpenings: [0, 1, 2, 3],
            outputOpenings: [],
            allowedRotationsDegrees: [0, 90, 180, 270]
        },
        modeCalibration: mode => {
            const terminalCapture = (mode?.ability === 'end' || mode?.terminal === true) &&
                mode?.transferType === 'capture' && mode?.inputOpening != null;
            if (terminalCapture) return terminalModeCalibration(mode, TOP_TRACK_HEIGHT);
            return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-verified-dynamic-evidence-whitelist' };
        },
        rejectedOrPendingClaims: [
            'Numerical capture radius, maximum accepted speed and formal dwell threshold remain physics-calibration quantities.'
        ],
        note: 'Reality photos, reviewed operation video and explicit user confirmation verify entry into the four-way terminal cavity and terminal capture behavior. Numerical capture thresholds remain unfrozen.'
    }
});

export const PORT_CONTINUITY_TOLERANCE = Object.freeze({
    // 0.02 cell = 0.96 GLB units.  This is below the observed 1-unit outer
    // shell inset and is not derived from physical success labels.
    distanceCells: 0.02,
    heightCells: 0.02,
    directionDegrees: 1,
    sharedBoundaryCells: 0.02
});

const BOUNDS = Object.freeze({
    min: Object.freeze({ x: -0.5, y: 0, z: -0.5 }),
    max: Object.freeze({ x: 0.5, y: 1, z: 0.5 })
});

function clone(value) {
    return JSON.parse(JSON.stringify(value));
}

function normalizeQuarterTurns(rotation = 0) {
    const turns = Math.round(Number(rotation || 0) / (Math.PI / 2));
    return ((turns % 4) + 4) % 4;
}

export function rotateDirection(dir, rotation = 0) {
    if (dir == null) return null;
    return (Number(dir) - normalizeQuarterTurns(rotation) + 4) % 4;
}

export function rotateLocalPoint(point, rotation = 0) {
    const angle = Number(rotation || 0);
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return {
        x: c * Number(point.x || 0) + s * Number(point.z || 0),
        y: Number(point.y || 0),
        z: -s * Number(point.x || 0) + c * Number(point.z || 0)
    };
}

function pointForOpening(opening, height) {
    const points = [
        { x: 0.5, y: height, z: 0 },
        { x: 0, y: height, z: 0.5 },
        { x: -0.5, y: height, z: 0 },
        { x: 0, y: height, z: -0.5 }
    ];
    return points[Number(opening)] || null;
}

function port(opening, height, kind) {
    const point = pointForOpening(opening, height);
    if (!point) return null;
    return { kind, opening: Number(opening), direction: Number(opening), point };
}

function isStraightLane(mode, lane) {
    return mode?.ability === 'straight' && mode?.entryLane === lane && mode?.exitLane === lane &&
        mode?.inputTravelDir === mode?.outputDir;
}

function isQuarterCurve(mode, lane) {
    return mode?.ability === 'curve' && mode?.entryLane === lane && mode?.exitLane === lane &&
        mode?.inputOpening != null && mode?.outputOpening != null &&
        mode.inputOpening !== mode.outputOpening && oppositeDir(mode.inputOpening) !== mode.outputOpening;
}

function contactModeCalibration(mode, inputHeight, outputHeight) {
    const input = port(mode?.inputOpening, inputHeight, 'input');
    const output = port(mode?.outputOpening, outputHeight, 'output');
    if (!input || !output) {
        return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-is-missing-a-contact-port' };
    }
    return {
        status: CALIBRATION_STATUS.VERIFIED,
        reason: null,
        ports: { input, output },
        trackHeight: inputHeight === outputHeight ? inputHeight : null,
        trackHeights: { input: inputHeight, output: outputHeight },
        tolerance: PORT_CONTINUITY_TOLERANCE
    };
}

function startModeCalibration(mode, outputHeight) {
    const output = port(mode?.outputOpening, outputHeight, 'output');
    if (!output) {
        return { status: CALIBRATION_STATUS.DISABLED, reason: 'start-mode-is-missing-an-output-port' };
    }
    return {
        status: CALIBRATION_STATUS.VERIFIED,
        reason: null,
        ports: { input: null, output },
        trackHeight: outputHeight,
        trackHeights: { input: null, output: outputHeight },
        initialization: {
            geometryOnly: true,
            releaseMethodStatus: CALIBRATION_STATUS.PENDING_DYNAMIC,
            initialSpeedStatus: CALIBRATION_STATUS.PENDING_DYNAMIC
        },
        tolerance: PORT_CONTINUITY_TOLERANCE
    };
}

function terminalModeCalibration(mode, inputHeight) {
    const input = port(mode?.inputOpening, inputHeight, 'input');
    if (!input) {
        return { status: CALIBRATION_STATUS.DISABLED, reason: 'terminal-mode-is-missing-an-input-port' };
    }
    return {
        status: CALIBRATION_STATUS.VERIFIED,
        reason: null,
        ports: { input, output: null },
        trackHeight: inputHeight,
        trackHeights: { input: inputHeight, output: null },
        tolerance: PORT_CONTINUITY_TOLERANCE
    };
}

export function getGeometryCalibration(modelName) {
    const record = MODEL_RECORDS[String(modelName)];
    if (!record) return null;
    return {
        version: GLB_GEOMETRY_CALIBRATION_VERSION,
        modelName: String(modelName),
        realPieceId: null,
        boundsCells: clone(BOUNDS),
        collider: {
            type: 'rapier-trimesh-from-render-mesh',
            displayGeometryEquivalent: true
        },
        ...record
    };
}

export function listGeometryCalibrations() {
    return Object.keys(MODEL_RECORDS).map(getGeometryCalibration);
}

export function calibrationForMode(modelName, mode) {
    const record = MODEL_RECORDS[String(modelName)];
    if (!record) return { status: CALIBRATION_STATUS.DISABLED, reason: 'geometry-model-not-registered' };
    if (typeof record.modeCalibration === 'function') return record.modeCalibration(mode);
    if (record.status !== CALIBRATION_STATUS.VERIFIED) {
        return { status: record.status, reason: 'geometry-mode-awaits-human-confirmation' };
    }
    if (typeof record.verifiedMode !== 'function') {
        return {
            status: mode?.ability === 'support' ? CALIBRATION_STATUS.VERIFIED : CALIBRATION_STATUS.DISABLED,
            reason: mode?.ability === 'support' ? null : 'verified-model-does-not-expose-motion-ports'
        };
    }
    if (!record.verifiedMode(mode)) {
        return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-not-in-verified-geometry-whitelist' };
    }
    const input = port(mode.inputOpening, record.trackHeight, 'input');
    const output = port(mode.outputOpening, record.trackHeight, 'output');
    if (!input || !output) {
        return { status: CALIBRATION_STATUS.DISABLED, reason: 'mode-is-missing-a-contact-port' };
    }
    return {
        status: CALIBRATION_STATUS.VERIFIED,
        reason: null,
        ports: { input, output },
        trackHeight: record.trackHeight,
        tolerance: PORT_CONTINUITY_TOLERANCE
    };
}

export function annotateModeGeometry(modelName, mode) {
    const calibration = calibrationForMode(modelName, mode);
    return {
        ...mode,
        geometryCalibrationVersion: GLB_GEOMETRY_CALIBRATION_VERSION,
        geometryStatus: calibration.status,
        geometryFailureReason: calibration.reason || null,
        geometryPorts: calibration.ports ? clone(calibration.ports) : null
    };
}

export function portToGridWorld(placement, selectedPort) {
    if (!placement || !selectedPort?.point) return null;
    return {
        x: Number(placement.col || 0) + Number(selectedPort.point.x || 0),
        y: Number(placement.layer || 0) + Number(selectedPort.point.y || 0),
        z: Number(placement.row || 0) + Number(selectedPort.point.z || 0)
    };
}

function distance(a, b) {
    if (!a || !b) return Infinity;
    return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function horizontalDistance(a, b) {
    if (!a || !b) return Infinity;
    return Math.hypot(a.x - b.x, a.z - b.z);
}

export function evaluateFlightGeometry(sourcePlacement, receiverPlacement, options = {}) {
    const strict = options.mode === 'strict';
    const source = calibrationForMode(sourcePlacement?.modelName, sourcePlacement?.mode);
    const receiver = calibrationForMode(receiverPlacement?.modelName, receiverPlacement?.mode);
    const pending = [source, receiver].filter(item => item.status !== CALIBRATION_STATUS.VERIFIED);
    return {
        ok: !strict || pending.length === 0,
        type: 'flight',
        physicalContactRequired: false,
        status: pending.length ? 'pending-calibration' : 'verified',
        reasons: strict && pending.length ? ['flight-release-or-receiver-geometry-unverified'] : [],
        sourceStatus: source.status,
        receiverStatus: receiver.status,
        theoreticalLanding: options.theoreticalLanding || null,
        receiverRegion: options.receiverRegion || null
    };
}

export function evaluatePortContinuity(previousPlacement, nextPlacement, options = {}) {
    const mode = options.mode || 'diagnostic';
    const tolerance = { ...PORT_CONTINUITY_TOLERANCE, ...(options.tolerance || {}) };
    if (options.edgeType === 'flight') {
        return evaluateFlightGeometry(previousPlacement, nextPlacement, options);
    }
    const previous = calibrationForMode(previousPlacement?.modelName, previousPlacement?.mode);
    const next = calibrationForMode(nextPlacement?.modelName, nextPlacement?.mode);
    const statuses = [previous.status, next.status];
    if (statuses.some(status => status !== CALIBRATION_STATUS.VERIFIED)) {
        const reasons = [];
        if (previous.status !== CALIBRATION_STATUS.VERIFIED) reasons.push(`unverified-exit:${previousPlacement?.modelName || 'unknown'}`);
        if (next.status !== CALIBRATION_STATUS.VERIFIED) reasons.push(`unverified-entry:${nextPlacement?.modelName || 'unknown'}`);
        return {
            ok: mode !== 'strict',
            type: options.edgeType || 'contact',
            status: 'pending-calibration',
            reasons,
            previousStatus: previous.status,
            nextStatus: next.status
        };
    }
    if (!previous.ports?.output || !next.ports?.input) {
        const reasons = [];
        if (!previous.ports?.output) reasons.push(`missing-authoritative-exit:${previousPlacement?.modelName || 'unknown'}`);
        if (!next.ports?.input) reasons.push(`missing-authoritative-entry:${nextPlacement?.modelName || 'unknown'}`);
        return {
            ok: mode !== 'strict',
            hardConstraintPassed: false,
            type: options.edgeType || 'contact',
            status: 'invalid',
            reasons,
            previousStatus: previous.status,
            nextStatus: next.status
        };
    }
    const exitWorld = portToGridWorld(previousPlacement, previous.ports.output);
    const entryWorld = portToGridWorld(nextPlacement, next.ports.input);
    const distanceCells = distance(exitWorld, entryWorld);
    const heightErrorCells = Math.abs(exitWorld.y - entryWorld.y);
    const horizontalErrorCells = horizontalDistance(exitWorld, entryWorld);
    const expectedEntryOpening = oppositeDir(previous.ports.output.opening);
    const directionErrorDegrees = next.ports.input.opening === expectedEntryOpening ? 0 : 180;
    const reasons = [];
    if (distanceCells > tolerance.distanceCells) reasons.push('port-distance-exceeds-tolerance');
    if (horizontalErrorCells > tolerance.sharedBoundaryCells) reasons.push('ports-not-on-same-shared-boundary');
    if (heightErrorCells > tolerance.heightCells) reasons.push('track-height-mismatch');
    if (directionErrorDegrees > tolerance.directionDegrees) reasons.push('port-direction-mismatch');
    return {
        // Diagnostic mode preserves pre-calibration legacy demos while still
        // recording that the hard geometry gate failed. Strict planning is
        // the only mode allowed to create post-calibration reference routes.
        ok: reasons.length === 0 || mode !== 'strict',
        hardConstraintPassed: reasons.length === 0,
        type: options.edgeType || 'contact',
        status: reasons.length ? 'invalid' : 'verified',
        reasons,
        exitWorld,
        entryWorld,
        distanceCells,
        horizontalErrorCells,
        heightErrorCells,
        directionErrorDegrees,
        tolerance,
        colliderCheck: reasons.length ? 'boundary-gap-overlap-or-blockage-risk' : 'calibrated-boundary-openings-align'
    };
}

export function exportCalibrationTable() {
    return {
        version: GLB_GEOMETRY_CALIBRATION_VERSION,
        cellSize: GLB_CELL_SIZE,
        tolerance: { ...PORT_CONTINUITY_TOLERANCE },
        records: listGeometryCalibrations()
    };
}
