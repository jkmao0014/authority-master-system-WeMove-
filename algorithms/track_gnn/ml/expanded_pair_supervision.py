"""P54-AD TRAIN-only pair overlay and objective preflight; no model or optimizer run."""
import copy
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
import hard_ranking_coverage_plan as ac
import unified_physical_graph as base
import observed_validation_graph as graph

ROOT=base.ROOT
PLAN='output/hard-ranking-coverage-plan/p54ac-v1/6c95f353c362bb8d'
QA='output/hard-ranking-coverage-plan-qa/p54ac-v1/2026-10-24T02-36-40-474Z'
VERSION='physical120-expanded-pair-interface-p54ad-v1'
PARENT=ROOT/'output/expanded-pair-supervision/p54ad-v1'
ARMS=('original74','expanded108')
CODE=['ml/expanded_pair_supervision.py','ml/prepare_expanded_pair_supervision.py','scripts/run-expanded-pair-supervision.mjs']
SPEC=dict(role='train-new',graphs=120,arms=list(ARMS),minimumSuccessfulTimeGapSeconds=.5,
    eligibility='same original TRAIN pool and closure component; exact full globalRaw; different encoded layouts; observed labels only',
    loss='unchanged P54Z pointwise multitask +0.1 component-macro successful-time softplus +0.1 component-macro opposite-capture softplus',
    pairWeights='each task separately: 1 / active component count / useful pairs in that component; no route-count increase claim',
    admission='interface/loss-check only; raw flags unchanged; new optimizer execution needs separately frozen training implementation and approval',
    preflight='one seeded full TRAIN120 DataLoader batch; zero leaf logits/regression; backward only to synthetic output leaves; no model forward or optimizer',
    futureComparison=dict(methods=list(ARMS),seeds=[20261024,20261025],updatesPerRun=300,maximumRuns=4,maximumUpdates=1200,
        schedule='joint multitask from step1 in both arms; no warmup; only pair set changes',
        initialization='fresh identical original orderedGNN initialization per seed;23986parameters; no weight reuse',
        optimizer='Adam lr0.001 weightDecay0',checkpointSteps=list(range(110,301,10)),
        selection='historical development VAL captureBCE+successful-time standardizedMSE; earliest exact tie, fixed representative seed20261024',
        primary='success-time pair concordance and pool regret, not pointwise MAE alone',
        evaluationPairs='unchanged old VAL pairs for both arms; expanded TRAIN relations never used as independent evaluation',
        caveat='old VAL36 reused development only; not independent testing; no statistical superiority or automatic web promotion'),
    candidateGenerationAuthorized=False,physicalTrialsAuthorized=0,optimizerStepsAuthorized=0,modelForwardsAuthorized=0,
    validationLabelReadAuthorized=False,testOpeningAuthorized=False,formalTrainingEligible=False)


def frozen_source():
    ac.prior.prior.audit.pin(PLAN,'output-manifest.json');ac.prior.prior.audit.pin(QA,'output-manifest.json')
    q=base.read(ROOT/QA/'verification-report.json')
    if not q['allEngineeringChecksPassed'] or q['freshChecks']!=864 or q['testOpened']:raise ValueError('P54AD AC QA gate')
    for f,h in q['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54AD AC QA implementation drift')
    p=base.read(ROOT/PLAN/'protocol.json')
    if base.file_sha(ROOT/PLAN/'protocol.json')!=base.sha(p) or p['specification']!=ac.SPEC:raise ValueError('P54AD AC protocol')
    for f,h in {**p['inputHashes'],**p['codeHashes']}.items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54AD frozen upstream drift')
    return p


def canonical_pairs(dataset,proposals,old,arm):
    if arm not in ARMS:raise ValueError('P54AD unknown arm')
    by_id={g['candidateId']:g for g in dataset};old_keys={tuple(sorted(p['candidateIds'])) for p in old};rows=[]
    if len(by_id)!=120 or any(g['reservedRole']!='train-new' for g in dataset):raise ValueError('P54AD TRAIN120 only')
    for p in proposals:
        if arm==ARMS[0] and tuple(p['candidateIds']) not in old_keys:continue
        ids=p['candidateIds'];a,b=[by_id[c] for c in ids]
        if (len(ids)!=2 or ids!=sorted(set(ids)) or p['reservedRole']!='train-new' or a['componentId']!=b['componentId']
                or a['poolId']!=b['poolId'] or a['globalRaw']!=b['globalRaw']):raise ValueError('P54AD unequal input or role')
        if base.sha([a[k] for k in ('nodeRaw','nodeModel','nodeMode','edgeIndex','edgeRaw','edgeType')])==base.sha([b[k] for k in ('nodeRaw','nodeModel','nodeMode','edgeIndex','edgeRaw','edgeType')]):
            raise ValueError('P54AD identical encoded layout')
        la,lb=a['labels'],b['labels'];ca,cb=la['classificationRaw'][0],lb['classificationRaw'][0]
        gap=la['regressionRaw'][0]-lb['regressionRaw'][0] if ca==cb==1 else None
        useful=bool(ca==cb==1 and la['regressionLossMask'][0] and lb['regressionLossMask'][0] and abs(gap)>=.5)
        contrast=ca!=cb;target=1 if useful and gap>0 else -1 if useful else None
        if (useful!=p['proposedSuccessfulTimeMask'] or contrast!=p['proposedCaptureContrastMask'] or target!=p['successfulTimeRankingTarget']
                or p['componentId']!=a['componentId'] or p['sameGlobalRawSHA256']!=base.sha(a['globalRaw'])
                or p['sourceRecordHashes']!=[g['observationProvenance']['sourceRecordSHA256'] for g in (a,b)]):raise ValueError('P54AD proposal labels/context drift')
        rows.append(dict(pairId='p54ad-pair-'+base.sha(ids)[:20],proposalPairId=p['proposalPairId'],candidateIds=ids,reservedRole='train-new',
            poolId=a['poolId'],componentId=a['componentId'],sameGlobalRawSHA256=base.sha(a['globalRaw']),
            rankingLabelMask=useful,rankingTarget=target,captureContrastMask=contrast,
            successfulTimeGapSeconds=gap,sourceRecordHashes=p['sourceRecordHashes'],
            originalStaticPair=tuple(ids) in old_keys,interfaceEligible=True,trainingAuthorized=False,formalTrainingEligible=False))
    if len(rows)!=len({r['pairId'] for r in rows}):raise ValueError('P54AD duplicate pair')
    for field,weight_field in [('rankingLabelMask','successfulTimeWeight'),('captureContrastMask','captureContrastWeight')]:
        counts=Counter(r['componentId'] for r in rows if r[field]);n=len(counts)
        for r in rows:r[weight_field]=1/(n*counts[r['componentId']]) if r[field] else 0.
    return rows


def coverage(rows):
    return dict(pairs=len(rows),successfulTimePairs=sum(r['rankingLabelMask'] for r in rows),captureContrasts=sum(r['captureContrastMask'] for r in rows),
        successComponents=len({r['componentId'] for r in rows if r['rankingLabelMask']}),
        captureComponents=len({r['componentId'] for r in rows if r['captureContrastMask']}),
        successfulTimeWeightSum=sum(r['successfulTimeWeight'] for r in rows),captureContrastWeightSum=sum(r['captureContrastWeight'] for r in rows))


class TrainPairOverlay(Dataset):
    """Read-only versioned supervision view, leaves every graph and old pair file intact."""
    def __init__(self,dataset,rows,arm):
        if arm not in ARMS or len(dataset)!=120 or any(g['reservedRole']!='train-new' for g in dataset):raise ValueError('P54AD overlay TRAIN120 scope')
        self.dataset=dataset;self.arm=arm;self.pairs=copy.deepcopy(rows)
        self.ids=[g['candidateId'] for g in dataset];self.by_id={g['candidateId']:g for g in dataset}
        if len(self.by_id)!=120:raise ValueError('P54AD duplicate route')
        self.validate()
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):return self.dataset[index]
    def validate(self):
        seen=set();expected={'original74':(74,27,9),'expanded108':(108,34,16)}[self.arm]
        for r in self.pairs:
            ids=r['candidateIds']
            if len(ids)!=2 or ids!=sorted(set(ids)) or tuple(ids) in seen or not set(ids)<=set(self.ids) or r['pairId']!='p54ad-pair-'+base.sha(ids)[:20]:raise ValueError('P54AD pair identity/foreign candidate')
            seen.add(tuple(ids));a,b=[self.by_id[c] for c in ids]
            if (r['reservedRole']!='train-new' or r['componentId']!=a['componentId'] or r['componentId']!=b['componentId']
                    or r['poolId']!=a['poolId'] or r['poolId']!=b['poolId'] or a['globalRaw']!=b['globalRaw']
                    or r['sameGlobalRawSHA256']!=base.sha(a['globalRaw']) or r['sourceRecordHashes']!=[g['observationProvenance']['sourceRecordSHA256'] for g in (a,b)]
                    or not r['interfaceEligible'] or r['trainingAuthorized'] or r['formalTrainingEligible']):raise ValueError('P54AD pair context/admission')
            ca,cb=[g['labels']['classificationRaw'][0] for g in (a,b)];gap=a['labels']['regressionRaw'][0]-b['labels']['regressionRaw'][0] if ca==cb==1 else None
            useful=bool(ca==cb==1 and all(g['labels']['regressionLossMask'][0] for g in (a,b)) and abs(gap)>=.5)
            sign=(1 if gap>0 else -1) if useful else None
            if r['rankingLabelMask']!=useful or r['rankingTarget']!=sign or r['captureContrastMask']!=(ca!=cb) or r['successfulTimeGapSeconds']!=gap:
                raise ValueError('P54AD pair mask/direction')
            if any(not g['labels']['classificationLossMask'][0] for g in (a,b)):raise ValueError('P54AD masked capture label')
        c=coverage(self.pairs)
        if (c['pairs'],c['successfulTimePairs'],c['captureContrasts'])!=expected:raise ValueError('P54AD complete pair coverage required')
        for mask,w in [('rankingLabelMask','successfulTimeWeight'),('captureContrastMask','captureContrastWeight')]:
            count=Counter(r['componentId'] for r in self.pairs if r[mask])
            for r in self.pairs:
                weight=1/(len(count)*count[r['componentId']]) if r[mask] else 0.
                if r[w]!=weight:raise ValueError('P54AD component-macro weight drift')
        base.finite(self.pairs)
    def loader(self,seed=20261024):
        return DataLoader(self,batch_size=120,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed),collate_fn=graph.collate)
    def objective(self,output,batch):
        self.validate()
        if (len(batch['candidateId'])!=120 or set(batch['candidateId'])!=set(self.ids) or set(batch['reservedRole'])!={'train-new'}):
            raise ValueError('P54AD objective requires exact full TRAIN120 batch')
        reference=graph.collate([self.by_id[c] for c in batch['candidateId']])
        for k,value in reference.items():
            if k not in batch or (not torch.equal(value,batch[k]) if torch.is_tensor(value) else value!=batch[k]):
                raise ValueError('P54AD batch content differs from frozen graphs: '+k)
        if output['capture'].shape!=(120,) or output['regression'].shape!=(120,4) or output['failure'].shape!=(120,len(self.dataset.registry['failure'])):
            raise ValueError('P54AD output dimensions')
        if any(not torch.isfinite(v).all() for v in output.values()):raise ValueError('P54AD nonfinite outputs')
        # Reuse the old pointwise and component-macro implementation, not a changed physics target.
        loss,detail=ac.prior.prior.objective(output,batch,self.pairs,'ordered-component-contrast')
        return loss,detail


def output_leaf_smoke(overlay):
    batch=next(iter(overlay.loader()));by_id={c:i for i,c in enumerate(batch['candidateId'])}
    failure_classes=len(overlay.dataset.registry['failure'])
    output=dict(capture=torch.zeros(120,requires_grad=True),regression=torch.zeros(120,4,requires_grad=True),
        failure=torch.zeros(120,failure_classes,requires_grad=True))
    loss,detail=overlay.objective(output,batch)
    expected_time=torch.zeros(120);expected_capture=torch.zeros(120)
    # d softplus(-s*(a-b)) at zero = -s/2; weights are task/component specific.
    for r in overlay.pairs:
        a,b=[by_id[c] for c in r['candidateIds']]
        if r['rankingLabelMask']:
            v=-r['rankingTarget']*.5*r['successfulTimeWeight'];expected_time[a]+=v;expected_time[b]-=v
        if r['captureContrastMask']:
            sign=float(batch['classification'][a,0]-batch['classification'][b,0]);v=-sign*.5*r['captureContrastWeight'];expected_capture[a]+=v;expected_capture[b]-=v
    terms,_=ac.prior.prior.pair_terms(output,batch,overlay.pairs)
    time_grad=torch.autograd.grad(terms['balancedSuccessTime'],output['regression'],retain_graph=True)[0][:,0]
    capture_grad=torch.autograd.grad(terms['captureContrast'],output['capture'],retain_graph=True)[0]
    if not torch.allclose(time_grad,expected_time,atol=1e-7) or not torch.allclose(capture_grad,expected_capture,atol=1e-7):raise ValueError('P54AD independent pair gradient mismatch')
    loss.backward()
    if not torch.isfinite(loss) or any(v.grad is None or not torch.isfinite(v.grad).all() for v in output.values()):raise ValueError('P54AD output leaf gradient')
    return dict(arm=overlay.arm,graphs=120,batchOrderSHA256=base.sha(batch['candidateId']),loss=float(loss.detach()),
        counts=detail,coverage=coverage(overlay.pairs),finiteLossAndOutputLeafGradients=True,independentPairGradientsMatch=True,
        modelForwards=0,optimizerSteps=0,trainingRuns=0,syntheticOutputCheckNotPerformanceEvidence=True,formalTrainingEligible=False)


def build():
    with ac.prior.learn.train_only_guard(),ac.prior.prior.audit.spatial.optimizer_guard():
        frozen_source();dataset,old,models=ac.load_evidence()
        ac.provenance_audit(dataset)
        proposals=[json.loads(l) for l in (ROOT/PLAN/'proposed-pair-relations.jsonl').read_text(encoding='utf8').splitlines()]
        rows={arm:canonical_pairs(dataset,proposals,old,arm) for arm in ARMS}
        views={arm:TrainPairOverlay(dataset,rows[arm],arm) for arm in ARMS}
        smoke=[output_leaf_smoke(views[arm]) for arm in ARMS]
        files={arm+'-pairs.json':rows[arm] for arm in ARMS}
        files['interface-smoke.json']=smoke
        files['interface-admission.json']=dict(version=VERSION,trainCandidateIds=[g['candidateId'] for g in dataset],
            pairCoverage={arm:coverage(rows[arm]) for arm in ARMS},interfaceReady=True,trainingAuthorized=False,
            optimizerStepsAuthorized=0,physicsTrialsAuthorized=0,modelForwardsAuthorized=0,validationLabelsParsed=0,
            sourceDiagnosticFlagsUnchanged=True,oldPairFilesUnchanged=True,newIndependentRoutes=0,testOpened=False,formalTrainingEligible=False)
        files['comparison-proposal.json']=dict(**SPEC['futureComparison'],executionAuthorized=False,needsSeparateTrainingProtocol=True,formalTrainingEligible=False)
        base.finite(files);return files


def inputs():
    result={}
    for d,m in [(PLAN,'output-manifest.json'),(QA,'output-manifest.json')]:
        for f in [m,*base.read(ROOT/d/m)['files']]:result[d+'/'+f]=base.file_sha(ROOT/d/f)
    return result


def prepare(verify_directory=None):
    files=build();p=dict(version=VERSION,specification=SPEC,inputHashes=inputs(),codeHashes={f:base.file_sha(ROOT/f) for f in CODE},formalTrainingEligible=False)
    h=base.sha(p);directory=PARENT/h[:16]
    if verify_directory is not None and (ROOT/verify_directory).resolve()!=directory.resolve():raise ValueError('P54AD verify context')
    payload={'protocol.json':p,'protocol-manifest.json':dict(protocolSHA256=h),**files}
    if verify_directory is not None and not (directory/'freeze-record.json').exists():raise ValueError('P54AD missing freeze')
    if not (directory/'freeze-record.json').exists():
        ac.prior.prior.core.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,frozenAtUtc=datetime.now(timezone.utc).isoformat(),beforeAnyNewTraining=True,trainingAuthorized=False))
    if base.read(directory/'freeze-record.json')['protocolSHA256']!=h:raise ValueError('P54AD freeze context')
    for f,v in payload.items():
        if verify_directory is not None and not (directory/f).exists():raise ValueError('P54AD missing artifact')
        ac.prior.prior.core.immutable(directory/f,v)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in [*payload,'freeze-record.json']})
    if verify_directory is not None and not (directory/'output-manifest.json').exists():raise ValueError('P54AD missing manifest')
    ac.prior.prior.core.immutable(directory/'output-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,interfaceReady=True,graphs=120,
        original=files['interface-admission.json']['pairCoverage'][ARMS[0]],expanded=files['interface-admission.json']['pairCoverage'][ARMS[1]],
        newPhysicalTrials=0,newTrainingRuns=0,optimizerSteps=0,modelForwards=0,testOpened=False,formalTrainingEligible=False)
