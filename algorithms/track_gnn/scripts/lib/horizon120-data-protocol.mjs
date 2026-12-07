// P54-A: full development protocol and prelabel graphs only. No world or training execution.
import { buildProtocol as previous,stable,finite,fingerprint,ROLES,MECHANISMS,SEED } from './extended-scope-data-protocol.mjs';
import { DIAGNOSTIC_PHYSICS,HORIZON_OBSERVER_VERSION,HORIZON_LABEL_VERSION,EXTENDED_SCOPE_VERSION } from '../../assets/vendor/motion-design/HorizonDiagnosticObserver.js';
export { stable,finite,fingerprint,ROLES,MECHANISMS,SEED };
export const VERSION='matched-time120-full-development-protocol-p54a-v1';
export const DATA_VERSION='matched-time120-two-layer-development-p54a-v1';
export const GRAPH_VERSION='horizon120-prelabel-entity-visit-graph-p54a-v1';
const need=(ok,why)=>{if(!ok)throw Error('P54A-'+why);};
export function buildProtocol(){const old=previous();return{
    version:VERSION,datasetVersion:DATA_VERSION,developmentOnly:true,formalTrainingEligible:false,rootSeed:SEED,
    objective:'maximize observed successful effective motion time within fixed inventory, geometry and120s physical observation',
    sourceGeometry:'exact144 frozen P52 candidate IDs, families, pools and original72/36/36 role assignments; no regeneration or reshuffle',
    scope:{placementLayers:2,functionalEntitiesIncludingMK:[6,24],maximumVisitsIncludingMK:32,inventoryCountsEachEntityOnce:true,
        supportsUseInventoryButNotFunctionalCount:true,differentPhysicalHolesOfOneEntityAllowed:true,repeatedSamePhysicalHoleForbidden:true},
    targets:{...old.targetsNotActualCounts,feasibleGeometryDemonstrated:true,geometryEvidence:'P52 frozen144 plus required fresh P54A rebuild'},
    grouping:old.grouping,matchedTasks:{...old.matchedTasks,rawGlobalTensorParityRequired:true,spatiallyDifferentHardPairRequired:true},
    physics:{parameters:DIAGNOSTIC_PHYSICS,observerVersion:HORIZON_OBSERVER_VERSION,labelVersion:HORIZON_LABEL_VERSION,scopeVersion:EXTENDED_SCOPE_VERSION,
        success:'ordered exits and registered airborne/landing evidence, then first qualified MK basin within120s; no residence requirement',
        effectiveTime:old.physics.effectiveTime,realGlbTrimeshes:true,realityCalibrated:false,noGuidanceOrVelocityReset:true,noManualSeamLoss:true,
        old60sPhysicsObserversAndLabelsRemainFrozen:true,onlyNumericalDifferenceFrom60s:{maxTime:{before:60,after:120}}},
    labels:old.labels,
    graphInput:{version:GRAPH_VERSION,dimensions:{node:29,edge:17,global:136},actualMaxTimeGlobalValue:120,
        vocabulary:'frozen P44 registry; explicit recorded UNK; no fitting on validation or test',
        prelabelOnlyThisStage:true,labelsAllNotRunAndMasked:true,normalizationFitted:false,
        futureTransformsFitOnTrainOnly:true,old60sCodecMayNotBeSilentlyReused:true,
        futureObservedLabelAdapterAndNormalizationRequireSeparateVersion:true,scoreDefined:false,noPrefixValueLabels:true},
    recordAdmission:{proposalOnlyThisStage:true,actualLabelsAdmittedNow:0,
        eligibleSource:'all12 fixed P53-B TRAIN-only diagnostic results, both successes and failures; no outcome based filtering',
        exactCandidateIdAndPhysicalContextHashRequired:true,sourceContextHashAndEnvelopeClaimHashesRequired:true,
        candidateGeometryPhysicsInitializationAssetsObserverLabelsAndEngineMustMatch:true,
        dataProtocolContextHashIsNotPhysicalExecutionContextHash:true,neverRewriteSourcePhysicalContextHash:true,
        sourceDiagnosticOnlyTrainingEligibleAndFormalFlagsMustRemainUnchanged:true,
        futureAdmissionMustBeExplicitReferencedDevelopmentRecordNotSourceRelabeling:true,
        mismatchedContext:'reject reuse and record reason; never change parameters/labels to force a match',
        no60sRecordReuseAs120sLabel:true,noPartialOrSuccessOnlyAdmissionOfThe12:true,
        qualificationIsNotAnImportedLabel:true,repeatExecutionOnlyUnderSeparatelyFrozenExecutionPlan:true},
    executionPlan:{authorizedRunsNow:0,plannedTargetRecords:144,eligibleReferencesNotAdmitted:12,
        potentialNewRunsAfterExplicitAdmission:132,otherwiseNewRuns:144,oneActualAttemptPerCandidatePerExecutionContext:true,
        nextStageNeedsFrozenExecutionContext:true,immutableClaimsResultsCheckpoints:true,noAutomaticRetryOfUnresolvedClaim:true,
        executionErrorsMaskedAndPreserved:true,order:'deterministic role phases then round-robin mechanisms and entity lengths, SHA seed tie breaks; no labels/GNN',
        trainingAndValidationOutputs:'versioned development records',testOutputs:'sealed label store; hashes/status only in public progress, no outcome metrics',
        allFailuresAndTrajectoriesRetained:true},
    trainingReadiness:{...old.trainingReadiness,notAuthorizedThisStage:true,full144LabelsAndGraphConversionRequired:true,
        captureHeadLossMaskRequiresNewObservedLabelAdapter:true,completeRouteRegressorNotAPrefixValueModel:true},
    evaluation:old.evaluation,
    testProtection:{role:'test-sealed-new',candidates:36,labelsCreatedNow:0,modelTestOpened:false,
        staticGeometryMayBeRead:true,physicalLabelsMustBeSealedAtFutureCollection:true,
        noTestLabelsOrOutcomeMetricsInTrainingSelectionOrNormalization:true,oneFrozenModelEvaluationWithImmutableOpeningRecord:true,
        trainingDiagnosticsMayInformNewProtocolButNeverRedistributeExistingFamilies:true},
    authorization:{candidateGeneration:0,physicalTrials:0,labelsAdmitted:0,normalizationFits:0,trainingRuns:0,modelTestOpenings:0},
    readiness:{graphPreflightRequired:true,qualificationAuditRequired:true,readyForBulkPhysics:false,readyForTraining:false}
};}
export function validateProtocol(p){need(stable(p)===stable(buildProtocol()),'protocol-drift');return true;}
export function qualifyDiagnosticReference(record,target){
    need(target.reservedRole==='train-new'&&target.referenceKind==='P53B-fixed12-qualification-only','reference-role-or-purpose');
    need(record.runStatus==='completed'&&record.executionError===null&&record.evaluation?.labelMask===true,'reference-not-valid-completed');
    need(record.candidateId===target.candidateId&&record.physicalContextHash===target.expectedPhysicalContextHash
        &&record.sourceContextHash===target.expectedSourceContextHash&&record.candidateSHA256===target.expectedCandidateSHA256,'reference-context-mismatch');
    need(stable(record.physics)===stable(DIAGNOSTIC_PHYSICS)&&record.observerVersion===HORIZON_OBSERVER_VERSION
        &&record.labelVersion===HORIZON_LABEL_VERSION&&record.scopeVersion===EXTENDED_SCOPE_VERSION,'reference-physics-or-label-mismatch');
    need(record.reservedRole==='train-new'&&record.diagnosticOnly===true&&record.trainingEligible===false&&record.formalTrainingEligible===false,'reference-original-flags-or-role');
    need(record.engineVersion===target.expectedEngineVersion&&stable(record.initialPosition)===stable(target.initialPosition),'reference-engine-or-initial-state');
    finite(record);return{candidateId:target.candidateId,physicalContextHash:record.physicalContextHash,
        sourceContextHash:record.sourceContextHash,status:'eligible-for-explicit-development-reference-not-admitted',
        sourceDiagnosticOnly:true,sourceTrainingEligible:false,sourceFormalTrainingEligible:false,
        actualLabelsAdmitted:0,labelValuesImported:false,formalTrainingEligible:false};
}
