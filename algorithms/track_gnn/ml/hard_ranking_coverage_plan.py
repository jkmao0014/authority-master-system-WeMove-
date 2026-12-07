"""P54-AC TRAIN-only pair/coverage planning. No candidates, physics, inference or fitting."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from itertools import combinations
import json
import math
import unified_physical_graph as base
import observed_validation_graph as graph
import physical120_static_graph as static
import staged_physical_development as prior

ROOT=base.ROOT
EXPERIMENT='ml/experiments/observed-validation-development/p54ab-v1/e714fd3bd980ddb0'
QA='output/staged-physical-development-qa/p54ab-v1/2026-10-24T01-50-42-697Z'
VERSION='physical120-hard-ranking-coverage-plan-p54ac-v1'
PARENT=ROOT/'output/hard-ranking-coverage-plan/p54ac-v1'
SEED=20261024
MECHANISMS=('registered-drop-to-ground-receiver','reuse-before-lower-ground-receiver','straight-fed-curved-return')
SPEC=dict(evidenceRole='train-new',trainingGraphs=120,minimumSuccessfulTimeGapSeconds=.5,
    pairPolicy='all within same TRAIN pool/component and identical full globalRaw; distinct model-input layouts; preserve original74 static pairs separately',
    predictionEvidence='four frozen AB final300 TRAIN prediction files only; not VAL-selected states or validation predictions; no model inference',
    priority='first review existing observed TRAIN pair relationships; new geometry/physics is a separate future proposal',
    futureTrainPoolsPerMechanism=4,futureValidationPoolsPerMechanism=2,candidatesPerPool=4,
    futureProposedTrainCandidates=48,futureProposedIndependentValidationCandidates=24,futureProposedMaximumTrials=72,
    futureProposedFirstTrainSmoke=12,futureProposedPerCandidateTrials=1,geometryAttemptLimitPerPool=512,
    anchorSelection='round-robin mechanisms; prefer unused TRAIN closure components; then TRAIN-only final-model time-ranking errors and useful-pair coverage; deterministic hash ties',
    futureScope=dict(placementLayers=2,functionalEntityMinimumIncludingMK=6,functionalEntityMaximumIncludingMK=24,maximumOrderedVisitsIncludingMK=32),
    futureGeometry='verified real GLB/ports/support/release/registered-transfer contracts only; complete pools frozen before outcomes; no successful-outcome quota or cherry-picking',
    validationBoundary='fresh components must be checked against the full ancestor/resource/shape closure and all old reserved/quarantined components before labels; old VAL36 historical development only',
    futureNormalization='a future admitted dataset/model version must use its TRAIN only; current vocab/normalizer never overwritten',
    physics=static.EXPECTED_PHYSICS,physicsChangesAuthorized=False,
    candidateGenerationAuthorizedNow=False,physicalTrialsAuthorizedNow=0,trainingRunsAuthorizedNow=0,modelEvaluationsAuthorizedNow=0,
    testOpeningAuthorized=False,oldLedgerWritesAllowed=False,remainingReservedTrain60Authorized=False,
    requiresSeparateExecutionApproval=True,formalTrainingEligible=False)
CODE=['ml/hard_ranking_coverage_plan.py','ml/prepare_hard_ranking_coverage_plan.py','scripts/run-hard-ranking-coverage-plan.mjs']


def assert_execution_not_authorized(plan):
    if plan['authorization']['physicalTrialsAuthorizedNow']!=0:raise ValueError('P54AC authority record drift')
    raise RuntimeError('P54AC planning only; candidate preparation and physical execution require separately frozen scopes and approval')


def load_evidence():
    audit=prior.prior.audit
    audit.pin(QA,'output-manifest.json');q=base.read(ROOT/QA/'verification-report.json')
    if not q['allEngineeringChecksPassed'] or q['freshChecks']!=583 or q['testOpened']:raise ValueError('P54AC AB readiness')
    for f,h in q['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54AC AB source drift')
    p=base.read(ROOT/EXPERIMENT/'protocol.json');h=base.file_sha(ROOT/EXPERIMENT/'protocol.json')
    if p['version']!=prior.VERSION or p['specification']!=prior.SPEC or base.read(ROOT/EXPERIMENT/'protocol-manifest.json')['protocolSHA256']!=h:
        raise ValueError('P54AC AB protocol drift')
    for f,v in {**p['inputHashes'],**p['codeHashes']}.items():
        if base.file_sha(ROOT/f)!=v:raise ValueError('P54AC AB dependency drift')
    manifest=audit.pin(EXPERIMENT,'result-manifest.json')
    dataset,pairs=audit.load_train();models={}
    for rid in prior.run_ids():
        rd=ROOT/EXPERIMENT/'runs'/rid;audit.pin(rd,'run-manifest.json')
        if base.file_sha(rd/'run-manifest.json')!=manifest['runs'][rid]:raise ValueError('P54AC model run drift')
        rows=[json.loads(s) for s in (rd/'final-train-predictions.jsonl').read_text(encoding='utf8').splitlines()]
        prior.prior.core.validate_predictions(rows,dataset.graphs)
        if len(rows)!=120 or any(r['reservedRole']!='train-new' for r in rows):raise ValueError('P54AC TRAIN prediction scope')
        models[rid]={r['candidateId']:r for r in rows}
    return dataset,pairs,models


def provenance_audit(dataset):
    result=[];names=base.global_features(dataset.schema['basinBoundaryVertices'])
    for g in dataset:
        o=g['observationProvenance'];path=ROOT/o['sourceEnvelope']
        if not path.resolve().is_relative_to(ROOT) or base.file_sha(path)!=o['sourceEnvelopeSHA256']:raise ValueError('P54AC TRAIN raw envelope drift')
        envelope=base.read(path);r=envelope['record'];ev=r['evaluation']
        if (r['candidateId']!=g['candidateId'] or r['reservedRole']!='train-new' or r['runStatus']!='completed' or r['executionError'] is not None
                or r['trialIndex']!=0 or r['physicalContextHash']!=o['sourcePhysicalContextHash'] or envelope['recordSHA256']!=o['sourceRecordSHA256']
                or ev!=o['evaluation'] or not ev['labelMask'] or r['physics']!=static.EXPECTED_PHYSICS
                or not r['diagnosticOnly'] or r['trainingEligible'] or r['formalTrainingEligible'] or not r['trajectory']):
            raise ValueError('P54AC real completed TRAIN observation/context')
        if g['labels']['classificationRaw'][0]!=int(ev['captured']) or g['labels']['regressionRaw'][2]!=ev['effectiveMotionTime']:
            raise ValueError('P54AC raw capture/time mismatch')
        inputs=dict(zip(names,g['globalRaw'],strict=True))
        if inputs['workspaceLayers']!=2 or inputs['functionalEntityMaximum']!=24 or not 6<=inputs['functionalEntities']<=24 or not 1<=g['visitCount']<=32:
            raise ValueError('P54AC current physical scope mismatch')
        if any(inputs['physics:'+k]!=static.EXPECTED_PHYSICS[k] for k in base.PHYSICS_KEYS):raise ValueError('P54AC physics input mismatch')
        result.append(dict(candidateId=g['candidateId'],sourceEnvelope=o['sourceEnvelope'],sourceEnvelopeSHA256=o['sourceEnvelopeSHA256'],
            sourceRecordSHA256=o['sourceRecordSHA256'],physicalContextHash=o['sourcePhysicalContextHash'],physicsSHA256=base.sha(r['physics']),
            functionalEntities=int(inputs['functionalEntities']),supportEntities=int(inputs['supportEntities']),orderedVisits=g['visitCount'],
            plannedReusedEntities=int(inputs['plannedReusedEntities']),captured=bool(ev['captured']),runStatus='completed',formalTrainingEligible=False))
    return result


def proposed_pairs(dataset,original,models):
    pools=defaultdict(list)
    for g in dataset:pools[g['poolId']].append(g)
    old={tuple(sorted(p['candidateIds'])):p for p in original};rows=[];contexts=defaultdict(list);excluded=[]
    for pool,graphs in sorted(pools.items()):
        graphs=sorted(graphs,key=lambda g:g['candidateId'])
        for g in graphs:
            key='p54ac-context-'+base.sha([pool,g['componentId'],g['globalRaw']])[:20]
            contexts[key].append(g)
        for a,b in combinations(graphs,2):
            if a['reservedRole']!='train-new' or b['reservedRole']!='train-new':raise ValueError('P54AC non-TRAIN pair')
            if a['componentId']!=b['componentId'] or a['globalRaw']!=b['globalRaw']:
                excluded.append(dict(candidateIds=[a['candidateId'],b['candidateId']],poolId=pool,
                    reason='different-component' if a['componentId']!=b['componentId'] else 'different-full-global-inputs',
                    candidateRecordsRetained=True,successfulTimeMask=False,captureContrastMask=False,formalTrainingEligible=False));continue
            keys=('nodeRaw','nodeModel','nodeMode','edgeIndex','edgeRaw','edgeType')
            if base.sha({k:a[k] for k in keys})==base.sha({k:b[k] for k in keys}):raise ValueError('P54AC identical encoded layout pair needs review')
            ids=[a['candidateId'],b['candidateId']];ca,cb=[g['labels']['classificationRaw'][0] for g in (a,b)]
            if not all(g['labels']['classificationLossMask'][0] for g in (a,b)):raise ValueError('P54AC unavailable capture outcome')
            gap=a['labels']['regressionRaw'][0]-b['labels']['regressionRaw'][0] if ca==cb==1 else None
            usable=ca==cb==1 and all(g['labels']['regressionLossMask'][0] for g in (a,b)) and abs(gap)>=.5
            reason='successful-time-pair' if usable else ('capture-contrast' if ca!=cb else ('successful-gap-below-threshold' if ca else 'both-failed-no-successful-time'))
            sign=1 if usable and gap>0 else -1 if usable else None
            votes=[]
            if usable:
                for rid,pred in models.items():
                    margin=sign*(pred[ids[0]]['regressionRaw'][0]-pred[ids[1]]['regressionRaw'][0])
                    votes.append(dict(runId=rid,correctCredit=.5 if margin==0 else float(margin>0)))
            source=old.get(tuple(ids))
            rows.append(dict(proposalPairId='p54ac-pair-'+base.sha(ids)[:20],candidateIds=ids,reservedRole='train-new',
                componentId=a['componentId'],poolId=pool,mechanism=a['mechanism'],sameGlobalRawSHA256=base.sha(a['globalRaw']),
                comparisonContextId='p54ac-context-'+base.sha([pool,a['componentId'],a['globalRaw']])[:20],
                originalStaticPair=source is not None,originalPairId=source['pairId'] if source else None,
                originalSuccessfulTimeMask=bool(source['rankingLabelMask']) if source else False,
                proposedSuccessfulTimeMask=bool(usable),proposedCaptureContrastMask=ca!=cb,successfulTimeGapSeconds=gap,
                successfulTimeRankingTarget=sign,reason=reason,trainFinalModelVotes=votes,
                sourceRecordHashes=[g['observationProvenance']['sourceRecordSHA256'] for g in (a,b)],
                proposalOnly=True,trainingAuthorized=False,formalTrainingEligible=False))
    if not set(old)<=set(tuple(p['candidateIds']) for p in rows):raise ValueError('P54AC original pair lost by context grouping')
    return rows,pools,contexts,excluded


def pool_coverage(contexts,pairs,provenance):
    facts={r['candidateId']:r for r in provenance};rows=[]
    for context,graphs in sorted(contexts.items()):
        ps=[p for p in pairs if p['comparisonContextId']==context];time=[p for p in ps if p['proposedSuccessfulTimeMask']]
        rows.append(dict(poolId=graphs[0]['poolId'],comparisonContextId=context,componentId=graphs[0]['componentId'],mechanism=graphs[0]['mechanism'],
            candidateIds=sorted(g['candidateId'] for g in graphs),captured=sum(g['labels']['classificationRaw'][0] for g in graphs),
            originalStaticPairs=sum(p['originalStaticPair'] for p in ps),originalTimePairs=sum(p['originalSuccessfulTimeMask'] for p in ps),
            allObservedTimePairs=len(time),additionalObservedTimePairs=sum(not p['originalStaticPair'] for p in time),
            captureContrasts=sum(p['proposedCaptureContrastMask'] for p in ps),
            trainRankingErrorCredits=sum(1-v['correctCredit'] for p in time for v in p['trainFinalModelVotes']),
            facts=[facts[g['candidateId']] for g in graphs],globalRawSHA256=base.sha(graphs[0]['globalRaw'])))
    return rows


def future_slots(coverage):
    by_mechanism={m:[p for p in coverage if p['mechanism']==m] for m in MECHANISMS};selected=[];used_pools=set();component_use=Counter()
    for round_index in range(4):
        for mechanism in MECHANISMS:
            choices=[p for p in by_mechanism[mechanism] if p['poolId'] not in used_pools and len(p['candidateIds'])>=2]
            if not choices:raise ValueError('P54AC insufficient existing TRAIN anchors')
            p=min(choices,key=lambda p:(component_use[p['componentId']],-p['trainRankingErrorCredits'],-p['allObservedTimePairs'],
                base.sha([SEED,p['poolId']])))
            selected.append(p);used_pools.add(p['poolId']);component_use[p['componentId']]+=1
    slots=[]
    for i,p in enumerate(selected):
        slots.append(dict(slotId='p54ac-train-slot-'+base.sha([SEED,p['poolId']])[:16],proposedRole='train-extension',mechanism=p['mechanism'],
            targetCandidateCount=4,candidateIds=[],actualCandidates=0,anchorCandidateIds=p['candidateIds'],anchorPoolId=p['poolId'],
            anchorComparisonContextId=p['comparisonContextId'],
            inheritedTrainComponentId=p['componentId'],requiredGlobalRawSHA256=p['globalRawSHA256'],
            anchorFactsAreNotNewLabels=True,geometryStatus='pending-evidence',physicalStatus='not-run',labelMask=False,
            proposedBatchIndex=i//3,executionAuthorized=False,formalTrainingEligible=False))
    for round_index in range(2):
        for m in MECHANISMS:
            slots.append(dict(slotId='p54ac-val-slot-'+base.sha([SEED,m,round_index])[:16],proposedRole='fresh-independent-development-validation',
                mechanism=m,targetCandidateCount=4,candidateIds=[],actualCandidates=0,componentId=None,
                requiredAliasClosure='fresh disjoint ancestry/resource/shape component; real capacity not yet established',
                geometryStatus='pending-evidence',physicalStatus='not-run',labelMask=False,executionAuthorized=False,formalTrainingEligible=False))
    return slots


def build():
    with prior.learn.train_only_guard(),prior.prior.audit.spatial.optimizer_guard():
        dataset,old,models=load_evidence();provenance=provenance_audit(dataset);pairs,pools,contexts,excluded=proposed_pairs(dataset,old,models)
        coverage=pool_coverage(contexts,pairs,provenance);slots=future_slots(coverage)
        closure=base.read(prior.prior.core.GRAPH/'component-audit.json');known={g['candidateId'] for g in dataset}
        if not closure['ancestorResourceShapeClosureApplied'] or not closure['noHeldoutOrQuarantineOverlap']:raise ValueError('P54AC original closure proof')
        components=closure['allComponents'];owners={cid:c['componentId'] for c in components for cid in c['candidateIds']}
        if len(owners)!=1689 or any(owners[g['candidateId']]!=g['componentId'] for g in dataset):raise ValueError('P54AC full closure identity')
        aliases=sorted({alias for c in components for alias in c['aliases']})
        success=[p for p in pairs if p['proposedSuccessfulTimeMask']];contrast=[p for p in pairs if p['proposedCaptureContrastMask']]
        summary=dict(trainingGraphs=120,captured=sum(g['labels']['classificationRaw'][0] for g in dataset),pools=len(pools),
            comparisonContexts=len(contexts),excludedDifferentInputPairs=len(excluded),
            components=len({g['componentId'] for g in dataset}),originalStaticPairs=len(old),originalUsefulTimePairs=sum(p['rankingLabelMask'] for p in old),
            allWithinPoolPairs=len(pairs),observedUsefulTimePairs=len(success),additionalUsefulTimePairs=sum(not p['originalStaticPair'] for p in success),
            usefulTimePairComponents=len({p['componentId'] for p in success}),observedCaptureContrasts=len(contrast),
            additionalCaptureContrasts=sum(not p['originalStaticPair'] for p in contrast),pairReasons=dict(Counter(p['reason'] for p in pairs)),
            perMechanism={m:dict(routes=sum(g['mechanism']==m for g in dataset),pools=len({g['poolId'] for g in dataset if g['mechanism']==m}),
                comparisonContexts=sum(p['mechanism']==m for p in coverage),
                observedTimePairs=sum(p['mechanism']==m for p in success),additionalTimePairs=sum(p['mechanism']==m and not p['originalStaticPair'] for p in success),
                captureContrasts=sum(p['mechanism']==m for p in contrast)) for m in MECHANISMS},
            selectedTrainAnchorPools=12,selectedTrainAnchorComponents=len({s['inheritedTrainComponentId'] for s in slots if s['proposedRole']=='train-extension'}),
            futureProposedTrainCandidates=48,futureProposedValidationCandidates=24,actualNewCandidates=0,newPhysicalResults=0,newTrainingRuns=0,
            validationGraphLabelsParsed=0,testOpened=False,geometryReadiness=False,physicalExecutionAuthorized=False,trainingAuthorized=False,formalTrainingEligible=False)
        authorization={k:SPEC[k] for k in ('candidateGenerationAuthorizedNow','physicalTrialsAuthorizedNow','trainingRunsAuthorizedNow','modelEvaluationsAuthorizedNow',
            'testOpeningAuthorized','oldLedgerWritesAllowed','remainingReservedTrain60Authorized','requiresSeparateExecutionApproval')}
        proposal=dict(version=VERSION,priority=['review additional observed TRAIN supervision without new simulation','separately prepare and audit72 prospective geometry slots before any labeling'],
            authorization=authorization,futureMaximumTrials=72,futureFirstSmoke=dict(candidateCount=12,trainOnly=True,selection='one complete four-layout pool per mechanism, before physical outcomes',requiresSeparateApproval=True),
            keepAllObservedFailures=True,noAutomaticOutcomeQuotaOrReplacement=True,
            futureMandatoryGates=['all new IDs and actual geometry content hashes bound before labels','full ancestor/resource/shape closure checked including reserved test and quarantine metadata',
                'TRAIN children inherit TRAIN component; fresh validation components must not touch any old exposure',
                'full global vector equality within each pool, real GLB ports/support/release and registered transfers verified',
                'same frozen physics and first-MK capture semantics, no proxy/ideal labels',
                'not-run/execution-error isolated; no labels inferred from anchor observations','all complete pools retained even if every candidate fails',
                'new train-only preprocessing/admission/model version; never overwrite old graph/normalizer/pairs',
                'no independent performance claim using old VAL36'],
            currentFutureCapacity='unknown until real geometry and full closure audit; slot quotas are not existing candidates',formalTrainingEligible=False)
        closure_report=dict(allFacts=1689,allComponents=len(components),blockedAliases=aliases,
            knownTrainCandidateIds=sorted(known),futureValidationReady=False,
            reason='blocked metadata are not outcome labels; proposed fresh components do not exist yet and are not proven disjoint',formalTrainingEligible=False)
        files={'coverage-summary.json':summary,'train-pool-coverage.json':coverage,'proposed-pair-relations.jsonl':pairs,
            'excluded-nonmatched-pairs.jsonl':excluded,
            'raw-train-provenance-audit.json':provenance,'future-geometry-slots.json':slots,'augmentation-proposal.json':proposal,'closure-boundary.json':closure_report}
        base.finite(files);return dataset,files


def input_hashes(dataset):
    result=prior.input_hashes()
    for directory,name in [(EXPERIMENT,'result-manifest.json'),(QA,'output-manifest.json')]:
        d=ROOT/directory;m=base.read(d/name)
        for f in [name,*m['files']]:result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    d=ROOT/EXPERIMENT
    for f in ('protocol.json','protocol-manifest.json','freeze-record.json','development-admission.json','preservation-report.json'):
        result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    for rid in prior.run_ids():
        rd=d/'runs'/rid
        for f in ['run-manifest.json',*base.read(rd/'run-manifest.json')['files']]:result[(rd/f).relative_to(ROOT).as_posix()]=base.file_sha(rd/f)
    for g in dataset:
        o=g['observationProvenance'];result[o['sourceEnvelope']]=o['sourceEnvelopeSHA256']
    return result


def prepare(directory=None):
    dataset,files=build();p=dict(version=VERSION,specification=SPEC,trainingCandidateIds=[g['candidateId'] for g in dataset],
        inputHashes=input_hashes(dataset),codeHashes={f:base.file_sha(ROOT/f) for f in CODE},formalTrainingEligible=False)
    h=base.sha(p);output=PARENT/h[:16];verify_only=directory is not None
    if verify_only and (ROOT/directory).resolve()!=output.resolve():raise ValueError('P54AC verification directory/context mismatch')
    payload={'protocol.json':base.encode(p),'protocol-manifest.json':base.encode(dict(protocolSHA256=h))}
    for f,value in files.items():payload[f]=b''.join(base.encode(row) for row in value) if f.endswith('.jsonl') else base.encode(value)
    freeze=output/'freeze-record.json'
    if verify_only and not freeze.exists():raise ValueError('P54AC missing pre-execution freeze')
    if not freeze.exists():prior.prior.core.immutable(freeze,dict(protocolSHA256=h,frozenAtUtc=datetime.now(timezone.utc).isoformat(),
        beforeAnyNewCandidateOrPhysicalTrial=True,physicalTrialsAuthorizedNow=0,formalTrainingEligible=False))
    if base.read(freeze)['protocolSHA256']!=h:raise ValueError('P54AC freeze mismatch')
    for f,value in payload.items():
        if verify_only and not (output/f).exists():raise ValueError('P54AC missing planning artifact')
        prior.prior.core.immutable(output/f,value)
    m=dict(version=VERSION,protocolSHA256=h,files={f:base.file_sha(output/f) for f in [*payload,'freeze-record.json']})
    if verify_only and not (output/'output-manifest.json').exists():raise ValueError('P54AC missing manifest')
    prior.prior.core.immutable(output/'output-manifest.json',m)
    return dict(output=output.relative_to(ROOT).as_posix(),protocolSHA256=h,**files['coverage-summary.json'])
