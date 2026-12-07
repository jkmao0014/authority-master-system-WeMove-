// Protocol validation only. This module never executes search, physics or training.
export const MULTILAYER_EXPERIMENT_PROTOCOL_VERSION = 'physical-multilayer-experiment-p22-v1';
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
function requireCondition(ok, reason) { if (!ok) throw Error('P22-protocol: ' + reason); }
export function validateMultilayerExperimentProtocol(p) {
    requireCondition(p.version === MULTILAYER_EXPERIMENT_PROTOCOL_VERSION && p.status === 'confirmed-protocol-only', 'version-or-status');
    const d = p.decisionRecord, s = p.scope, physics = p.physics, labels = p.labels, batch = p.firstDevelopmentBatch, later = p.laterTrainingAndEvaluation, state = p.implementationStatus;
    requireCondition(d.source === 'direct-user-confirmation' && Number.isFinite(Date.parse(d.recordedAtUTC)), 'unconfirmed-user-decisions');
    requireCondition(d.capture === 'first-qualified-MK-basin-event' && d.maxPlacementLayers === 2
        && same(d.functionalEntityRangeIncludingMK, [6, 16]) && d.newObservationHorizonSeconds === 60, 'confirmed-choice-changed');
    requireCondition(p.problem.primaryObjective === 'maximize-effective-motion-time-among-captured-candidates'
        && p.problem.inventoryMustBeExhausted === false && p.problem.claimScope === 'best-observed-feasible-candidate-within-declared-search-budget', 'objective');
    requireCondition(s.defaultWorkspace.cols === 11 && s.defaultWorkspace.rows === 11 && s.defaultWorkspace.layers === 2
        && same(s.functionalEntityRangeIncludingMK, [6, 16]) && s.maxChannelVisitsIncludingMK === 32, 'bounded-first-round-scope');
    requireCondition(s.requiredMKEntityCount === 1 && s.supportModelName === '1.glb' && s.supportCountsTowardFunctionalInventory === false
        && s.supportEntitiesMustBeRecordedAndConstrained === true, 'resource-accounting');
    requireCondition(same(s.functionalModelNames, [...Array.from({ length: 10 }, (_, i) => (i + 2) + '.glb'), 'MK.glb'])
        && s.elevenPolicy === 'registered-static-drop-channel-only' && s.modePolicy === 'verified-ports-and-clearance-only-not-blanket-model-approval', 'verified-capabilities-only');
    requireCondition(s.sameEntityDifferentIndependentChannelsAllowed === true && s.samePhysicalChannelRepeatedInEitherDirectionAllowed === false
        && s.elevatedLayoutIsProofOfCrossLayerTraversal === false, 'reuse-and-layer-semantics');
    requireCondition(s.geometryGate.length === 9 && s.geometryGate.includes('real-ports') && s.geometryGate.includes('support')
        && s.prohibitedCapabilities.includes('12.glb') && s.prohibitedCapabilities.includes('fallback-geometry'), 'hard-gates');
    requireCondition(physics.newObservationHorizonSeconds === 60 && physics.uniformFriction === 0.2 && physics.initialSpeedCells === 0.7
        && physics.gravityCells === -1.2 && physics.preserveRestitutionAndDamping === true
        && physics.preserveCollisionMeshesAndTolerances === true && physics.additionalPerJointSpeedPenalty === false
        && physics.legacyThirtySecondLabelsMayBeRelabeled === false && physics.realityCalibrated === false, 'physics-scope-and-history');
    requireCondition(same(physics.allowedBaselineOverrides, ['version', 'maxTime', 'labelVersion']), 'unauthorized-physics-overrides');
    requireCondition(labels.version === 'ordered-first-MK-basin-within-60s-p22-v1'
        && labels.capture.definition === 'first-qualified-MK-basin-event-after-all-planned-ordered-exits'
        && labels.capture.requiredDwellSeconds === 0 && labels.capture.requiresEntityReuse === false
        && labels.capture.requiresActualMKContactAndExistingBasinPredicate === true && labels.capture.stopAtFirstQualifiedCapture === true
        && labels.capture.requiresAirborne === 'only-if-declared-terminal-transfer-is-passive-flight', 'general-success-not-reuse-only');
    requireCondition(labels.newObserverRequiredForNonReuseControls === true && labels.oldP12ObserverMayBeReusedUnchangedForGeneralSuccess === false, 'legacy-observer-not-general');
    requireCondition(labels.effectiveMotionTime.speedThresholdCellsPerSecond === 0.025
        && labels.effectiveMotionTime.successTimeRegressionMask === 'completed-and-captured-only'
        && labels.effectiveMotionTime.failedObservedTimeMayBeUsedAsSuccessfulTime === false && labels.effectiveMotionTime.timeoutIsCensored === true
        && labels.notRunAndExecutionError.captureLabel === null && labels.notRunAndExecutionError.labelMask === false
        && labels.programErrorsArePhysicalNegatives === false && labels.scoreReplacesOriginalLabels === false, 'label-mask-or-time-censoring');
    requireCondition(batch.plannedCandidates === 120 && batch.plannedBatchSize === 30 && batch.minimumDistinctStructuralFamilies === 12
        && batch.renameRotateTranslateOrSwapModelCreatesIndependentFamily === false && batch.selectionBeforeNewPhysicalLabels === true
        && batch.strataMayBeFalselyMarkedCovered === false && batch.allOutcomesAndTrajectoriesRetained === true, 'development-sampling');
    requireCondition(later.splitUnit === 'connected-components-of-task-family-route-family-and-lineage'
        && later.fullRoutesPrefixesAndAugmentationsRemainTogether === true && later.oldSealedTestsRemainUnopened === true
        && later.newIndependentTestFamiliesRequired === true && later.normalizationFitFromTrainOnly === true
        && later.futureRealTrajectoryOrOutcomesAsInputFeatures === false && later.noObservedCompletionProvesInfeasible === false, 'leakage-or-false-negative');
    requireCondition(later.primaryBudgetComparison === 'equal-real-Rapier-validation-budget'
        && later.secondaryBudgetComparison === 'equal-node-expansion-budget-separate-experiment'
        && later.reportWallTimeAndGnnOverhead === true && later.legacyModelsMayBeChanged === false, 'fair-comparison');
    requireCondition(batch.trainingEligible === false && batch.formalTrainingEligible === false && p.formalTrainingEligible === false
        && batch.executionAuthorizedByThisProtocolStage === false && later.trainingAuthorizedByThisProtocolStage === false, 'no-execution-authorization');
    requireCondition(state.problemDefinitionConfirmed === true && state.newSixtySecondRunnerImplemented === false
        && state.generalOrderedBasinObserverImplemented === false && state.multiFamilyGeneratorImplemented === false
        && state.newPhysicalRuns === 0 && state.newTrainingSamples === 0 && state.newGnnTraining === false
        && state.runtimeOrWebChangedByProtocol === false, 'protocol-not-implemented-runtime');
    return { valid: true, problemDefinitionComplete: true, runnable: false, physicalRunsAuthorized: false, gnnTrainingAuthorized: false };
}
export function materializeProposedPhysics(protocol, baseline) {
    validateMultilayerExperimentProtocol(protocol);
    requireCondition(baseline.version === 'uniform-friction-gravity-v1' && baseline.maxTime === 30
        && baseline.friction === protocol.physics.uniformFriction && baseline.initialSpeedCells === protocol.physics.initialSpeedCells
        && baseline.gravityCells === protocol.physics.gravityCells, 'baseline-mismatch');
    const proposed = { ...baseline, version: protocol.physics.newContextVersion, maxTime: 60, labelVersion: protocol.labels.version };
    const changed = Object.keys(baseline).filter(key => !same(baseline[key], proposed[key]));
    requireCondition(same(changed.slice().sort(), protocol.physics.allowedBaselineOverrides.slice().sort()), 'unexpected-dynamics-change');
    return { physics: proposed, changedKeys: changed, runtimeInstalled: false };
}
