import { buildIdealTrackPath, IDEAL_TRACK_PATH_VERSION } from './IdealTrackPath.js';

export const IDEAL_MOTION_OBJECTIVE_VERSION = 'ideal-motion-v1';
export const IDEAL_MOTION_SCHEMA_VERSION = 'ideal-motion-record-v1';
export const DEFAULT_IDEAL_SPEED_CELLS_PER_SECOND = 1;

export const IDEAL_MOTION_ASSUMPTIONS = Object.freeze({
    followsVerifiedCenterline: true,
    constantSpeed: true,
    frictionIgnored: true,
    dragIgnored: true,
    collisionEnergyLossIgnored: true,
    derailmentIgnored: true,
    reachesMkWhenCenterlineAvailable: true
});

function finitePositive(value, fallback) {
    const number = Number(value);
    return Number.isFinite(number) && number > 0 ? number : fallback;
}

function geometryStatus(candidate) {
    if (candidate?.geometryStatus) return candidate.geometryStatus;
    const connections = candidate?.connections || candidate?.design?.connections || [];
    return connections.length && connections.every(edge => edge?.geometry?.hardConstraintPassed === true)
        ? 'geometry-verified'
        : 'pending-evidence';
}

/**
 * Build an ideal-motion evaluation record from geometry only.
 *
 * This function intentionally does not read or mutate Rapier labels, historical
 * GNN predictions, reality evidence, or their status fields.
 */
export function createIdealMotionRecord(candidate, options = {}) {
    const speed = finitePositive(
        options.idealSpeedCellsPerSecond,
        DEFAULT_IDEAL_SPEED_CELLS_PER_SECOND
    );
    const centerline = candidate?.centerline?.version === IDEAL_TRACK_PATH_VERSION
        ? candidate.centerline
        : buildIdealTrackPath(candidate, options.centerlineOptions);
    const verified = geometryStatus(candidate) === 'geometry-verified';
    const evaluable = verified && centerline.status === 'available';
    const totalLengthCells = evaluable ? Number(centerline.totalLengthCells) : null;

    return {
        schemaVersion: IDEAL_MOTION_SCHEMA_VERSION,
        objectiveVersion: IDEAL_MOTION_OBJECTIVE_VERSION,
        candidateId: candidate?.candidateId ?? null,
        routeFamilyId: candidate?.routeFamilyId ?? null,
        geometryStatus: geometryStatus(candidate),
        centerlineVersion: centerline.version,
        centerlineStatus: centerline.status,
        centerlineLengthCells: totalLengthCells,
        idealSpeedCellsPerSecond: speed,
        idealMotionTimeSeconds: evaluable ? totalLengthCells / speed : null,
        idealPathStatus: evaluable ? 'not-run' : 'centerline-unavailable',
        idealOutcome: evaluable ? 'ideal-path-reaches-MK' : null,
        assumptions: { ...IDEAL_MOTION_ASSUMPTIONS },
        physicsIsolation: {
            rapierUsedForObjective: false,
            historicalGnnUsedForObjective: false,
            realityEvidenceUsedForObjective: false,
            historicalPhysicsLabelsReadOnly: true
        },
        dataQualification: {
            datasetStatus: 'ideal-motion-development',
            calibrationStatus: 'physics-not-applicable-to-objective',
            formalTrainingEligible: false
        }
    };
}

export function markIdealMotionCompleted(record) {
    if (record?.objectiveVersion !== IDEAL_MOTION_OBJECTIVE_VERSION) {
        throw new Error('ideal-motion-objective-version-mismatch');
    }
    if (record.centerlineStatus !== 'available' || record.idealMotionTimeSeconds === null) {
        throw new Error('ideal-motion-centerline-unavailable');
    }
    return { ...record, idealPathStatus: 'completed' };
}

export function compareIdealMotionRecords(a, b) {
    const aValid = a?.geometryStatus === 'geometry-verified' && a?.centerlineStatus === 'available';
    const bValid = b?.geometryStatus === 'geometry-verified' && b?.centerlineStatus === 'available';
    if (aValid !== bValid) return bValid ? 1 : -1;
    return Number(b?.centerlineLengthCells ?? -Infinity) - Number(a?.centerlineLengthCells ?? -Infinity)
        || String(a?.candidateId || '').localeCompare(String(b?.candidateId || ''));
}

function sequenceOf(value) {
    return value?.functionalSequence || value?.design?.functionalSequence || value?.sequence || [];
}

export function idealRouteGeometryMetrics(value) {
    const sequence = sequenceOf(value);
    const centerline = value?.centerline || buildIdealTrackPath({ functionalSequence: sequence });
    const cols = sequence.map(node => Number(node.col)).filter(Number.isFinite);
    const rows = sequence.map(node => Number(node.row)).filter(Number.isFinite);
    const spatialCoverageCells = cols.length && rows.length
        ? (Math.max(...cols) - Math.min(...cols) + 1) * (Math.max(...rows) - Math.min(...rows) + 1)
        : 0;
    const track = sequence.filter(node => node?.modelName !== 'MK.glb');
    const turnCount = track.filter(node => node?.mode?.ability === 'curve').length;
    const distinctTrackModelCount = new Set(track.map(node => node?.modelName)).size;
    return {
        functionalCount: sequence.length,
        centerlineLengthCells: Number(centerline?.totalLengthCells || 0),
        spatialCoverageCells,
        turnCount,
        distinctTrackModelCount,
        structuralComplexity: turnCount + distinctTrackModelCount,
        stableId: String(value?.candidateId || value?.id || '')
    };
}

export function compareIdealRouteCandidates(a, b) {
    const aa = idealRouteGeometryMetrics(a);
    const bb = idealRouteGeometryMetrics(b);
    const aValid = a?.geometryStatus == null || a.geometryStatus === 'geometry-verified';
    const bValid = b?.geometryStatus == null || b.geometryStatus === 'geometry-verified';
    return Number(bValid) - Number(aValid)
        || bb.functionalCount - aa.functionalCount
        || bb.centerlineLengthCells - aa.centerlineLengthCells
        || bb.spatialCoverageCells - aa.spatialCoverageCells
        || bb.structuralComplexity - aa.structuralComplexity
        || aa.stableId.localeCompare(bb.stableId);
}
