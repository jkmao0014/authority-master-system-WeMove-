export const IDEAL_TRACK_PATH_VERSION = 'verified-glb-centerline-v2-full-static';
export const IDEAL_TRACK_ALLOWED_MODELS = Object.freeze([
    '2.glb', '3.glb', '4.glb', '5.glb', '6.glb', '7.glb', '8.glb',
    '9.glb', '10.glb', '11.glb', '12.glb', 'MK.glb'
]);

const EPSILON = 1e-8;
const pointDistance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const clonePoint = point => ({ x: Number(point.x), y: Number(point.y), z: Number(point.z) });

function worldCellPoint(placement, localPoint) {
    return {
        x: Number(placement.col) + 0.5 + Number(localPoint.x),
        y: Number(placement.layer) + Number(localPoint.y),
        z: Number(placement.row) + 0.5 + Number(localPoint.z)
    };
}

function pointRecord(placement, sequenceIndex, localPoint) {
    return {
        ...worldCellPoint(placement, localPoint),
        local: clonePoint(localPoint),
        sequenceIndex,
        instanceId: placement.instanceId,
        modelName: placement.modelName,
        placement: { col: Number(placement.col), row: Number(placement.row), layer: Number(placement.layer) }
    };
}

function straightPoints(placement, sequenceIndex, input, output) {
    return [pointRecord(placement, sequenceIndex, input), pointRecord(placement, sequenceIndex, output)];
}

function turnPoints(placement, sequenceIndex, input, output, subdivisions = 12) {
    const center = { x: input.x + output.x, y: (input.y + output.y) / 2, z: input.z + output.z };
    const start = Math.atan2(input.z - center.z, input.x - center.x);
    const end = Math.atan2(output.z - center.z, output.x - center.x);
    let delta = end - start;
    while (delta > Math.PI) delta -= Math.PI * 2;
    while (delta < -Math.PI) delta += Math.PI * 2;
    if (Math.abs(Math.abs(delta) - Math.PI / 2) > 1e-5) return null;
    const radius = Math.hypot(input.x - center.x, input.z - center.z);
    return Array.from({ length: subdivisions + 1 }, (_, index) => {
        const ratio = index / subdivisions;
        const angle = start + delta * ratio;
        return pointRecord(placement, sequenceIndex, {
            x: center.x + Math.cos(angle) * radius,
            y: input.y + (output.y - input.y) * ratio,
            z: center.z + Math.sin(angle) * radius
        });
    });
}

function mkPoints(placement, sequenceIndex, input) {
    const captureCenter = { x: 0, y: input.y, z: 0 };
    return [pointRecord(placement, sequenceIndex, input), pointRecord(placement, sequenceIndex, captureCenter)];
}

function dropPoints(placement, sequenceIndex, input, output, subdivisions = 12) {
    const control1 = { x: input.x * 0.45, y: input.y, z: input.z * 0.45 };
    const control2 = { x: output.x * 0.45, y: output.y, z: output.z * 0.45 };
    return Array.from({ length: subdivisions + 1 }, (_, index) => {
        const t = index / subdivisions;
        const u = 1 - t;
        return pointRecord(placement, sequenceIndex, {
            x: u ** 3 * input.x + 3 * u ** 2 * t * control1.x + 3 * u * t ** 2 * control2.x + t ** 3 * output.x,
            y: u ** 3 * input.y + 3 * u ** 2 * t * control1.y + 3 * u * t ** 2 * control2.y + t ** 3 * output.y,
            z: u ** 3 * input.z + 3 * u ** 2 * t * control1.z + 3 * u * t ** 2 * control2.z + t ** 3 * output.z
        });
    });
}

function segmentLength(points) {
    let total = 0;
    for (let index = 1; index < points.length; index++) total += pointDistance(points[index - 1], points[index]);
    return total;
}

export function buildIdealTrackPath(candidate, options = {}) {
    const sequence = candidate?.functionalSequence || candidate?.design?.functionalSequence || [];
    const continuityTolerance = Number(options.continuityTolerance ?? 1e-6);
    const points = [];
    const segments = [];
    const failures = [];
    let cumulativeLengthCells = 0;
    for (let sequenceIndex = 0; sequenceIndex < sequence.length; sequenceIndex++) {
        const placement = sequence[sequenceIndex];
        const ports = placement?.mode?.geometryPorts;
        if (!IDEAL_TRACK_ALLOWED_MODELS.includes(placement?.modelName)) {
            failures.push({ sequenceIndex, modelName: placement?.modelName, reason: 'centerline-model-not-supported' });
            continue;
        }
        if (placement?.mode?.geometryStatus !== 'verified' || !ports?.input?.point) {
            failures.push({ sequenceIndex, modelName: placement?.modelName, reason: 'verified-input-port-unavailable' });
            continue;
        }
        let localPoints = null;
        if (placement.mode?.ability === 'straight' && ports.output?.point) {
            localPoints = straightPoints(placement, sequenceIndex, ports.input.point, ports.output.point);
        } else if (placement.mode?.ability === 'curve' && ports.output?.point) {
            localPoints = turnPoints(placement, sequenceIndex, ports.input.point, ports.output.point);
        } else if (placement.modelName === '11.glb' && placement.mode?.ability === 'drop' && ports.output?.point) {
            localPoints = dropPoints(placement, sequenceIndex, ports.input.point, ports.output.point);
        } else if (placement.modelName === '12.glb' && placement.mode?.ability === 'release' && ports.output?.point) {
            localPoints = dropPoints(placement, sequenceIndex, ports.input.point, ports.output.point);
        } else if (placement.modelName === 'MK.glb') {
            localPoints = mkPoints(placement, sequenceIndex, ports.input.point);
        }
        if (!localPoints) {
            failures.push({ sequenceIndex, modelName: placement.modelName, reason: 'centerline-geometry-unavailable' });
            continue;
        }
        if (points.length) {
            const gap = pointDistance(points.at(-1), localPoints[0]);
            if (gap > continuityTolerance) failures.push({ sequenceIndex, modelName: placement.modelName, reason: 'centerline-port-gap', gapCells: gap });
            else localPoints = localPoints.slice(1);
        }
        const completeSegmentPoints = points.length ? [points.at(-1), ...localPoints] : localPoints;
        const lengthCells = placement.mode?.ability === 'curve'
            ? Math.hypot(
                Number(ports.input.point.x) - (Number(ports.input.point.x) + Number(ports.output.point.x)),
                Number(ports.input.point.z) - (Number(ports.input.point.z) + Number(ports.output.point.z))
            ) * Math.PI / 2
            : segmentLength(completeSegmentPoints);
        const startDistanceCells = cumulativeLengthCells;
        cumulativeLengthCells += lengthCells;
        segments.push({
            sequenceIndex, instanceId: placement.instanceId, modelName: placement.modelName,
            segmentType: placement.modelName === '12.glb' ? 'release-geometry' : placement.mode?.ability === 'drop' ? 'three-dimensional-drop' : placement.modelName === 'MK.glb' ? 'capture' : placement.mode?.ability,
            lengthCells, startDistanceCells, endDistanceCells: cumulativeLengthCells,
            pointStartIndex: points.length ? points.length - 1 : 0,
            pointEndIndex: points.length + localPoints.length - 1
        });
        for (const point of localPoints) points.push({ ...point, distanceCells: 0 });
    }
    let distanceCells = 0;
    if (points.length) points[0].distanceCells = 0;
    for (const segment of segments) {
        const intervals = Math.max(1, segment.pointEndIndex - segment.pointStartIndex);
        for (let index = segment.pointStartIndex; index <= segment.pointEndIndex; index++) {
            const ratio = (index - segment.pointStartIndex) / intervals;
            points[index].distanceCells = segment.startDistanceCells + segment.lengthCells * ratio;
        }
        distanceCells = segment.endDistanceCells;
    }
    const uniqueMk = sequence.filter(item => item.modelName === 'MK.glb').length === 1 && sequence.at(-1)?.modelName === 'MK.glb';
    if (!uniqueMk) failures.push({ sequenceIndex: sequence.length - 1, modelName: sequence.at(-1)?.modelName, reason: 'unique-terminal-mk-required' });
    return {
        version: IDEAL_TRACK_PATH_VERSION,
        status: failures.length ? 'centerline-unavailable' : 'available',
        points,
        segments,
        totalLengthCells: distanceCells,
        continuityToleranceCells: continuityTolerance,
        failures
    };
}

export function sampleIdealTrackPath(path, distanceCells) {
    if (!path?.points?.length) return null;
    const target = Math.max(0, Math.min(Number(distanceCells) || 0, Number(path.totalLengthCells) || 0));
    let upperIndex = path.points.findIndex(point => point.distanceCells >= target - EPSILON);
    if (upperIndex < 0) upperIndex = path.points.length - 1;
    if (upperIndex === 0) return { ...path.points[0], progress: path.totalLengthCells ? target / path.totalLengthCells : 1 };
    const a = path.points[upperIndex - 1];
    const b = path.points[upperIndex];
    const span = b.distanceCells - a.distanceCells;
    const ratio = span > EPSILON ? (target - a.distanceCells) / span : 1;
    const x = a.x + (b.x - a.x) * ratio;
    const y = a.y + (b.y - a.y) * ratio;
    const z = a.z + (b.z - a.z) * ratio;
    const owner = ratio <= EPSILON ? a : b;
    return {
        x, y, z,
        local: {
            x: x - owner.placement.col - 0.5,
            y: y - owner.placement.layer,
            z: z - owner.placement.row - 0.5
        },
        sequenceIndex: owner.sequenceIndex,
        instanceId: owner.instanceId,
        modelName: owner.modelName,
        distanceCells: target,
        progress: path.totalLengthCells ? target / path.totalLengthCells : 1
    };
}

export function compareGeometryProxyCandidates(a, b) {
    return Number(b.centerline?.totalLengthCells ?? -Infinity) - Number(a.centerline?.totalLengthCells ?? -Infinity)
        || Number(b.functionalSequence?.length || 0) - Number(a.functionalSequence?.length || 0)
        || String(a.candidateId || '').localeCompare(String(b.candidateId || ''));
}
