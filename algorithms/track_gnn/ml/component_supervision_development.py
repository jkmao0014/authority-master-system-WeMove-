"""P54-Z fixed 2x2 supervision development comparison, same frozen ordered encoder."""
import copy
import io
import math
from collections import defaultdict
from datetime import datetime,timezone
import torch
import torch.nn.functional as F
import unified_physical_graph as base
import observed_validation_graph as graph
import physical_supervision_audit as audit

ROOT=base.ROOT
ordered=audit.prior
core=ordered.prior
VERSION='physical120-component-supervision-development-p54z-v1'
DIAG='ml/diagnostics/physical120-supervision/p54y-v1/7b389e570edc5b94'
QA='output/physical-supervision-audit-qa/p54y-v1/2026-10-24T01-04-26-400Z'
PARENT=ROOT/'ml/experiments/observed-validation-development/p54z-v1'
BASELINE='ordered-original-pair'
NEW_METHODS=('ordered-component-pair','ordered-capture-contrast','ordered-component-contrast')
METHODS=(BASELINE,)+NEW_METHODS
ARMS={BASELINE:dict(componentBalanced=False,captureContrast=False),
    NEW_METHODS[0]:dict(componentBalanced=True,captureContrast=False),
    NEW_METHODS[1]:dict(componentBalanced=False,captureContrast=True),
    NEW_METHODS[2]:dict(componentBalanced=True,captureContrast=True)}
SEEDS=ordered.SEEDS
SPEC=dict(epochs=60,batchSize=120,optimizer='Adam',learningRate=.001,weightDecay=0.,hidden=24,
    seeds=list(SEEDS),representativeSeed=SEEDS[0],methodOrder=list(METHODS),arms=ARMS,
    maximumNewRuns=6,maximumNewOptimizerSteps=360,reusedBaselineRuns=2,
    encoder='unchanged P54X OrderedPhysicalGNN,3 message rounds and ordered GRU; same23986parameters',
    baseTaskLoss=core.SPEC['loss'],successTimePairWeight=.1,captureContrastWeight=.1,
    successTimePair='softplus(-true successful-time sign * predicted standardized successful-time gap); both captured, abs gap>=0.5s',
    captureContrast='softplus(-(captureA-captureB)*(captureLogitA-captureLogitB)); known opposite outcomes only',
    pairAggregation='baseline/contrast: mean all useful pairs; component arms: mean within each component then mean components; each task separately',
    captureContrastAggregation='mean within each component then mean components; same in both contrast arms',
    baseTaskAggregation='unchanged original per-route masked losses, no component reweighting of pointwise tasks',
    coefficientSource='fixed0.1 matching existing pair coefficient, not fitted to VAL metrics or gradient ratios; no weight sweep',
    epochSelection=core.SPEC['epochSelection'],methodSelection=core.SPEC['architectureSelection'],
    classificationThreshold=.5,ranking=core.SPEC['ranking'],
    normalizationRefit=False,featureChanges=False,hyperparameterSearch=False,device='cpu',threads=1,deterministic=True,
    diagnosticGates=dict(directionalVsOriginal='strictly higher mean successful-time pair concordance AND lower regret; balanced accuracy not lower',
        advantageVsSimple='pair concordance>0.5, regret below historical MLP and constant, balanced accuracy>=constant, successful-time MAE below historical MLP',
        statisticalSuperiorityClaim=False,automaticWebPromotion=False),
    interpretation='post-diagnostic development factorial; previously used VAL36, not independent testing; new capture and time terms have different labels',
    physicalRuns=0,testOpeningAuthorized=False,webReplacementAuthorized=False,formalTrainingEligible=False)
CODE=['ml/component_supervision_development.py','ml/train_component_supervision_development.py','scripts/run-component-supervision-development.mjs']


def run_ids():return [f'{m}-{s}' for s in SEEDS for m in NEW_METHODS]


def baseline_bindings():
    result=[]
    for seed in SEEDS:
        d=ROOT/audit.EXPERIMENT/'runs'/f'ordered-gnn-pair-{seed}'
        result.append(dict(method=BASELINE,sourceMethod='ordered-gnn-pair',seed=seed,runDirectory=d.relative_to(ROOT).as_posix(),
            runManifestSHA256=base.file_sha(d/'run-manifest.json'),checkpointSHA256=base.file_sha(d/'selected.pt')))
    return result


def load_data():
    # Verify the complete TRAIN-only audit and its preserved upstream artifacts before a new development admission.
    audit.load_plan(DIAG);audit.pin(DIAG,'result-manifest.json');audit.pin(QA,'output-manifest.json')
    proof=base.read(ROOT/QA/'verification-report.json')
    if not proof['allEngineeringChecksPassed'] or proof['freshChecks']!=427 or proof['testOpened']:
        raise ValueError('P54Z Y readiness')
    for f,h in proof['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54Z Y code drift')
    return core.load_data()


def input_hashes():
    result=audit.input_hashes()
    for directory,manifest_name in [(DIAG,'result-manifest.json'),(QA,'output-manifest.json')]:
        d=ROOT/directory
        for name in [manifest_name,*base.read(d/manifest_name)['files']]:
            result[(d/name).relative_to(ROOT).as_posix()]=base.file_sha(d/name)
    for name in ('protocol.json','protocol-manifest.json','freeze-record.json','preservation-report.json','preservation-manifest.json','protected-before.json'):
        f=ROOT/DIAG/name;result[f.relative_to(ROOT).as_posix()]=base.file_sha(f)
    return result


def prepare():
    data=load_data()
    protocol=dict(version=VERSION,specification=SPEC,runOrder=run_ids(),inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},baselineBindings=baseline_bindings(),
        runtime=base.read(ROOT/audit.EXPERIMENT/'protocol.json')['runtime'],
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES},
        authorization=dict(source='user 继续 after completed P54Y audit and bounded supervision comparison next step',
            maximumNewRuns=6,maximumNewOptimizerSteps=360,trainRole='train-new',validationRole='evaluation-only-no-gradients',
            sourceDiagnosticFlagsRewritten=False,testOpeningAuthorized=False),
        transparency='post-diagnostic development; fixed before any P54Z fitting; no independent final-test claim',formalTrainingEligible=False)
    h=base.sha(protocol);directory=PARENT/h[:16]
    core.immutable(directory/'protocol.json',protocol);core.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    core.immutable(directory/'development-admission.json',dict(protocolSHA256=h,authorizedNewRunIds=run_ids(),maximumNewRuns=6,maximumOptimizerSteps=360,
        optimizationCandidateIds=protocol['splitCandidateIds']['train-new'],evaluationOnlyCandidateIds=protocol['splitCandidateIds']['validation-new'],
        sourceDiagnosticFlagsUnchanged=True,testOpeningAuthorized=False,formalTrainingEligible=False))
    if not (directory/'freeze-record.json').exists():
        if (directory/'runs').exists():raise ValueError('P54Z late freeze')
        core.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeAnyNewTrainingRun=True,frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,newRuns=6,reusedBaselines=2,maximumOptimizerSteps=360)


def load_plan(directory):
    directory=(ROOT/directory).resolve();h=base.file_sha(directory/'protocol.json');p=base.read(directory/'protocol.json')
    if (directory.parent!=PARENT.resolve() or directory.name!=h[:16] or p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids()
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54Z frozen protocol')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE} or p['baselineBindings']!=baseline_bindings():
        raise ValueError('P54Z frozen code/input/baseline drift')
    admission=base.read(directory/'development-admission.json');f=base.read(directory/'freeze-record.json');data=load_data()
    ids={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES}
    if (p['splitCandidateIds']!=ids or admission['optimizationCandidateIds']!=ids['train-new'] or admission['evaluationOnlyCandidateIds']!=ids['validation-new']
            or admission['authorizedNewRunIds']!=run_ids() or admission['maximumNewRuns']!=6 or admission['maximumOptimizerSteps']!=360
            or admission['protocolSHA256']!=h or admission['testOpeningAuthorized'] or f['protocolSHA256']!=h or not f['beforeAnyNewTrainingRun']):
        raise ValueError('P54Z frozen admission')
    return directory,h,data


def build_model(method,registry):
    if method not in METHODS:raise ValueError('P54Z unknown method')
    return ordered.build_model('ordered-gnn-pair',registry)


def component_mean(terms,zero):
    groups=defaultdict(list)
    for component,value in terms:groups[component].append(value)
    return (torch.stack([torch.stack(values).mean() for values in groups.values()]).mean() if groups else zero),len(groups)


def pair_terms(output,batch,pairs):
    if not batch['reservedRole'] or set(batch['reservedRole'])!={'train-new'} or any(p.get('reservedRole','train-new')!='train-new' for p in pairs):
        raise ValueError('P54Z pair training requires TRAIN only')
    if len(set(batch['candidateId']))!=len(batch['candidateId']):raise ValueError('P54Z duplicate candidate')
    ids={c:i for i,c in enumerate(batch['candidateId'])};success=[];contrasts=[];seen=set()
    # Reuse original successful-label and signed-gap guards before changing only aggregation.
    original,n=graph.paired_time_loss(output,batch,pairs)
    for p in pairs:
        if p['pairId'] in seen:raise ValueError('P54Z duplicate pair')
        seen.add(p['pairId'])
        if not all(c in ids for c in p['candidateIds']):continue
        a,b=[ids[c] for c in p['candidateIds']];component=p['componentId']
        if batch['componentId'][a]!=component or batch['componentId'][b]!=component:raise ValueError('P54Z cross-component pair')
        if not batch['classificationLossMask'][[a,b],0].all():raise ValueError('P54Z unavailable capture labels')
        ca,cb=[int(batch['classification'][i,0]) for i in (a,b)]
        if ca not in (0,1) or cb not in (0,1):raise ValueError('P54Z invalid capture target')
        if p['rankingLabelMask']:
            if ca!=1 or cb!=1:raise ValueError('P54Z failed pair cannot be successful-time pair')
            success.append((component,F.softplus(-p['rankingTarget']*(output['regression'][a,0]-output['regression'][b,0]))))
        if ca!=cb:contrasts.append((component,F.softplus(-(ca-cb)*(output['capture'][a]-output['capture'][b]))))
    if len(success)!=n:raise ValueError('P54Z successful pair count mismatch')
    balanced,ncomp=component_mean(success,output['regression'].sum()*0)
    contrast,ncontrastcomp=component_mean(contrasts,output['capture'].sum()*0)
    return dict(originalSuccessTime=original,balancedSuccessTime=balanced,captureContrast=contrast),dict(successPairs=n,successComponents=ncomp,captureContrastPairs=len(contrasts),captureContrastComponents=ncontrastcomp)


def objective(output,batch,pairs,method):
    if method not in METHODS:raise ValueError('P54Z unknown objective')
    task,detail=graph.multitask_loss(output,batch);terms,counts=pair_terms(output,batch,pairs);arm=ARMS[method]
    time=terms['balancedSuccessTime'] if arm['componentBalanced'] else terms['originalSuccessTime']
    contrast=terms['captureContrast'] if arm['captureContrast'] else terms['captureContrast']*0
    loss=task+.1*time+.1*contrast
    return loss,dict(trainingTaskLoss=float(task.detach()),trainingSuccessPairLoss=float(time.detach()),
        trainingOriginalSuccessPairLoss=float(terms['originalSuccessTime'].detach()),trainingCaptureContrastLoss=float(terms['captureContrast'].detach()),
        taskLosses=detail,**counts)


def capture_pair_metrics(rows,dataset,pairs):
    core.validate_predictions(rows,dataset.graphs);by_id={r['candidateId']:r for r in rows};gs={g['candidateId']:g for g in dataset};terms=[]
    for p in pairs:
        a,b=p['candidateIds'];ga,gb=gs[a],gs[b]
        if ga['reservedRole']!=dataset.role or gb['reservedRole']!=dataset.role:raise ValueError('P54Z metric pair role')
        ca,cb=[g['labels']['classificationRaw'][0] for g in (ga,gb)]
        if ca==cb:continue
        margin=(ca-cb)*(by_id[a]['captureLogit']-by_id[b]['captureLogit'])
        terms.append((p['componentId'],.5 if margin==0 else float(margin>0)))
    groups=defaultdict(list)
    for key,value in terms:groups[key].append(value)
    return dict(pairs=len(terms),components=len(groups),concordance=sum(v for _,v in terms)/len(terms) if terms else None,
        componentMacroConcordance=sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else None)


def evaluate(rows,dataset,pairs):
    result=core.evaluate(rows,dataset,{tuple(sorted(p['candidateIds'])) for p in pairs})
    result['captureContrastPairs']=capture_pair_metrics(rows,dataset,pairs)
    return result


def train_one(data,method,seed):
    if method not in NEW_METHODS or seed not in SEEDS:raise ValueError('P54Z unregistered training run')
    core.configure();torch.manual_seed(seed);batch=graph.collate(data['train-new'].graphs);ordered.validate_sequence_batch(batch)
    if len(batch['candidateId'])!=120 or set(batch['reservedRole'])!={'train-new'}:raise ValueError('P54Z optimizer scope')
    model=build_model(method,data['train-new'].registry);initial=audit.spatial.batch_hash(model.state_dict())
    source=next(b for b in baseline_bindings() if b['seed']==seed)
    if initial!=audit.sha_metadata(ROOT/source['runDirectory']/'report.json','initialTensorStateSHA256'):raise ValueError('P54Z initialization differs from control')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);history=[];best=None;best_epoch=None;score=float('inf')
    for epoch in range(1,61):
        model.train();optimizer.zero_grad(set_to_none=True);loss,detail=objective(model(batch),batch,data['pairs']['train-new'],method)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('P54Z nonfinite loss/gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('P54Z nonfinite weights')
        rows=core.predictions(model,data['validation-new']);criterion=core.metrics.selection_criterion(rows,data['validation-new'].graphs)
        history.append(dict(epoch=epoch,trainingLoss=float(loss.detach()),**detail,validationCriterion=criterion))
        if criterion['value']<score:score=criterion['value'];best=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(best);selected=audit.spatial.batch_hash(best)
    if initial==selected:raise ValueError('P54Z unchanged fitted weights')
    tr,vr=[core.predictions(model,data[r]) for r in graph.ROLES]
    report=dict(method=method,seed=seed,bestEpoch=best_epoch,epochs=60,optimizerSteps=60,optimizationGraphs=120,validationGradientSteps=0,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=selected,parameterCount=sum(p.numel() for p in model.parameters()),
        arm=ARMS[method],weightsChanged=True,gradientsFinite=True,
        train=evaluate(tr,data['train-new'],data['pairs']['train-new']),validation=evaluate(vr,data['validation-new'],data['pairs']['validation-new']),
        testOpened=False,formalTrainingEligible=False)
    return best,report,history,tr,vr


def verify_run(directory,h,data,method,seed):
    m=base.read(directory/'run-manifest.json')
    expected={'claim.json','selected.pt','report.json','learning-curves.json','train-predictions.jsonl','validation-predictions.jsonl'}
    if m['protocolSHA256']!=h or m['method']!=method or m['seed']!=seed or set(m['files'])!=expected:raise ValueError('P54Z run identity/files')
    for f,v in m['files'].items():
        if base.file_sha(directory/f)!=v:raise ValueError('P54Z output drift')
    ck=torch.load(directory/'selected.pt',map_location='cpu',weights_only=True);r=base.read(directory/'report.json');curve=base.read(directory/'learning-curves.json')
    if (ck['protocolSHA256']!=h or ck['method']!=method or ck['seed']!=seed or ck['epoch']!=r['bestEpoch'] or r['method']!=method or r['seed']!=seed
            or audit.spatial.batch_hash(ck['stateDict'])!=r['selectedTensorStateSHA256'] or r['arm']!=ARMS[method]):raise ValueError('P54Z checkpoint binding')
    if (len(curve)!=60 or [c['epoch'] for c in curve]!=list(range(1,61)) or min(curve,key=lambda c:(c['validationCriterion']['value'],c['epoch']))['epoch']!=r['bestEpoch']
            or r['optimizerSteps']!=60 or r['validationGradientSteps']!=0 or not r['gradientsFinite']):raise ValueError('P54Z fixed budget/selection')
    for c in curve:
        if (c['successPairs']!=27 or c['successComponents']!=9 or c['captureContrastPairs']!=9
                or abs(c['trainingLoss']-c['trainingTaskLoss']-.1*c['trainingSuccessPairLoss']-(.1*c['trainingCaptureContrastLoss'] if ARMS[method]['captureContrast'] else 0))>2e-6):
            raise ValueError('P54Z loss integration or TRAIN coverage')
    model=build_model(method,data['train-new'].registry);model.load_state_dict(ck['stateDict'])
    for role,name in [('train-new','train'),('validation-new','validation')]:
        rows=core.predictions(model,data[role])
        if b''.join(base.encode(p) for p in rows)!=(directory/(name+'-predictions.jsonl')).read_bytes() or evaluate(rows,data[role],data['pairs'][role])!=r[name]:
            raise ValueError('P54Z prediction/metric reproducibility')
    return r


def load_baselines(data):
    reports=[]
    for b in baseline_bindings():
        rd=ROOT/b['runDirectory'];r=copy.deepcopy(ordered.verify_run(rd,base.file_sha(ROOT/audit.EXPERIMENT/'protocol.json'),data,b['sourceMethod'],b['seed']))
        r['method']=BASELINE;r['arm']=ARMS[BASELINE];r['reusedFrozenBaseline']=True
        for role,name in [('train-new','train'),('validation-new','validation')]:
            rows=[__import__('json').loads(s) for s in (rd/(name+'-predictions.jsonl')).read_text(encoding='utf8').splitlines()]
            r[name]['captureContrastPairs']=capture_pair_metrics(rows,data[role],data['pairs'][role])
        reports.append(r)
    return reports


def aggregate(reports,data):
    def stats(values):
        if any(v is None for v in values):return dict(values=values,mean=None,populationStd=None)
        average=sum(values)/len(values)
        return dict(values=values,mean=average,populationStd=math.sqrt(sum((v-average)**2 for v in values)/len(values)))
    extract={'criterion':lambda r:r['selectionCriterion']['value'],'balancedAccuracy':lambda r:r['capture']['BalancedAccuracy'],
        'accuracy':lambda r:r['capture']['Accuracy'],'ROC_AUC':lambda r:r['capture']['ROCAUC'],
        'successfulTimeMAE':lambda r:r[graph.REGRESSIONS[0]]['MAE'],
        'pairConcordance':lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda r:r['routeSelection']['top1CaptureRate'],'top3AnyCaptureRate':lambda r:r['routeSelection']['top3AnyCaptureRate'],
        'meanRegretSeconds':lambda r:r['routeSelection']['meanRegretSeconds'],
        'captureContrastConcordance':lambda r:r['captureContrastPairs']['concordance']}
    comp={m:{key:stats([fn(r['validation']) for r in reports if r['method']==m]) for key,fn in extract.items()} for m in METHODS}
    get=lambda m,key:comp[m][key]['mean'];selected=min(METHODS,key=lambda m:(get(m,'criterion'),METHODS.index(m)))
    old=base.read(ROOT/audit.EXPERIMENT/'comparison-report.json');simple=old['comparisons']['global-mlp'];constant=old['constantBaseline']
    gates={m:dict(directionalVsOriginal=get(m,'pairConcordance')>get(BASELINE,'pairConcordance') and get(m,'meanRegretSeconds')<get(BASELINE,'meanRegretSeconds') and get(m,'balancedAccuracy')>=get(BASELINE,'balancedAccuracy'),
        advantageVsSimple=get(m,'pairConcordance')>.5 and get(m,'meanRegretSeconds')<min(simple['meanRegretSeconds']['mean'],constant['routeSelection']['meanRegretSeconds'])
            and get(m,'balancedAccuracy')>=constant['capture']['BalancedAccuracy'] and get(m,'successfulTimeMAE')<simple['successfulTimeMAE']['mean']) for m in NEW_METHODS}
    contrasts=[]
    for a,b,name in [(NEW_METHODS[0],BASELINE,'component-without-capture-contrast'),(NEW_METHODS[1],BASELINE,'capture-without-component-balance'),
            (NEW_METHODS[2],NEW_METHODS[1],'component-with-capture-contrast'),(NEW_METHODS[2],NEW_METHODS[0],'capture-with-component-balance')]:
        contrasts.append(dict(name=name,newMethod=a,reference=b,meanDifferences={k:get(a,k)-get(b,k) if get(a,k) is not None and get(b,k) is not None else None for k in extract}))
    return dict(version=VERSION,comparisons=comp,controlledContrasts=contrasts,validationSelectedMethod=selected,representativeSeed=SEEDS[0],
        representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]},diagnosticGates=gates,newTrainingRuns=6,newOptimizerSteps=360,reusedBaselineRuns=2,
        parameterCounts={r['method']:r['parameterCount'] for r in reports},historicalSimpleReferences=dict(MLP=simple,constant=constant),
        statisticalSuperiorityEstablished=False,webPromotionAuthorized=False,testOpened=False,formalTrainingEligible=False,
        limitations=['VAL36 reused for development, not independent final testing','6 useful success-time VAL pairs in2 components;2 seeds not statistical proof',
            'capture contrast supervision concerns capture logits, not failed successful-time labels',
            'component averaging is not new independent data; sparse mechanisms remain','finite pre-generated candidate pool, not online-search or global-optimality proof'])


def train(directory,verify_only=False):
    directory,h,data=load_plan(directory);reports=load_baselines(data);new_steps=0;new_runs=0
    for seed in SEEDS:
        for method in NEW_METHODS:
            rd=directory/'runs'/f'{method}-{seed}'
            if (rd/'run-manifest.json').exists():reports.append(verify_run(rd,h,data,method,seed));continue
            if verify_only:raise ValueError('P54Z verification cannot fit incomplete run')
            if (rd/'claim.json').exists():raise ValueError('P54Z interrupted claim requires review, no automatic repeat')
            core.immutable(rd/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=60,startedAtUtc=datetime.now(timezone.utc).isoformat()))
            print(f'P54Z {method} seed={seed} fixed60 TRAIN updates',file=__import__('sys').stderr,flush=True)
            state,r,history,tr,vr=train_one(data,method,seed);buffer=io.BytesIO()
            torch.save(dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,epoch=r['bestEpoch'],stateDict=state,
                developmentOnly=True,formalTrainingEligible=False),buffer)
            files={'selected.pt':buffer.getvalue(),'report.json':base.encode(r),'learning-curves.json':base.encode(history),
                'train-predictions.jsonl':b''.join(base.encode(p) for p in tr),'validation-predictions.jsonl':b''.join(base.encode(p) for p in vr)}
            for f,b in files.items():core.immutable(rd/f,b)
            core.immutable(rd/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,files={f:base.file_sha(rd/f) for f in list(files)+['claim.json']}))
            reports.append(verify_run(rd,h,data,method,seed));new_steps+=60;new_runs+=1
    result=aggregate(reports,data);method=result['validationSelectedMethod'];seed=SEEDS[0]
    checkpoint=(ROOT/audit.EXPERIMENT/'runs'/f'ordered-gnn-pair-{seed}' if method==BASELINE else directory/'runs'/f'{method}-{seed}')/'selected.pt'
    r=next(r for r in reports if r['method']==method and r['seed']==seed)
    frozen=dict(version=VERSION,protocolSHA256=h,method=method,representativeSeed=seed,epoch=r['bestEpoch'],checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        checkpointSHA256=base.file_sha(checkpoint),classificationThreshold=.5,developmentOnly=True,webReplacement=False,testOpened=False,formalTrainingEligible=False)
    files={'comparison-report.json':base.encode(result),'frozen-selection.json':base.encode(frozen),'baseline-bindings.json':base.encode(baseline_bindings())}
    for f,b in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54Z missing aggregate')
        core.immutable(directory/f,b)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files},newRuns={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54Z missing manifest')
    core.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedNewRuns=6,reusedBaselineRuns=2,
        newRunsThisInvocation=new_runs,optimizerStepsThisInvocation=new_steps,totalNewOptimizerSteps=360,selectedMethod=method,
        representativeSeed=seed,testOpened=False,webModelReplaced=False,formalTrainingEligible=False)
