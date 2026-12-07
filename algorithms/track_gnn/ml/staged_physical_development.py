"""P54-AB fixed full-TRAIN120 capture warmup vs matched 300-update joint control."""
import copy
import io
import math
from datetime import datetime,timezone
import torch
import torch.nn.functional as F
import unified_physical_graph as base
import component_supervision_development as prior
import smallset_physical_learnability as learn

ROOT=base.ROOT
VERSION='physical120-staged-development-p54ab-v1'
DIAG='ml/experiments/observed-validation-development/p54aa-v1/ff18a429307a1a2b'
QA='output/smallset-physical-learnability-qa/p54aa-v1/2026-10-24T01-35-04-955Z'
PARENT=ROOT/'ml/experiments/observed-validation-development/p54ab-v1'
METHODS=('ordered-joint300','ordered-staged100-200')
SEEDS=prior.SEEDS
EVALUATION_STEPS=tuple(range(110,301,10))
SPEC=dict(steps=300,batchSize=120,methods=list(METHODS),seeds=list(SEEDS),representativeSeed=SEEDS[0],
    maximumNewRuns=4,maximumNewOptimizerSteps=1200,optimizer='Adam',learningRate=.001,weightDecay=0.,
    encoder='unchanged P54X OrderedPhysicalGNN,hidden24,23986parameters; fresh same seed, not AA memorization weights',
    control='300 full multibatch-task updates on identical TRAIN120; same initial state and total update count',
    staged='steps1..100 capture BCE only; steps101..300 original P54Z component-balanced+capture-contrast full objective',
    fullObjective=prior.SPEC['baseTaskLoss']+' +0.1 component-macro successful-time pairs +0.1 component-macro capture contrasts',
    optimizerTransition='single Adam instance retained across step100->101; no reset, LR change or parameter freezing; previously unused heads acquire state on first gradient',
    warmupUnusedHeads=['failure.bias','failure.weight','regression.bias','regression.weight'],
    warmupCountSource='fixed100 from TRAIN-only AA learning trajectory, not VAL schedule search',
    evaluationSteps=list(EVALUATION_STEPS),
    epochSelection='same original capture BCE + successful-time standardized MSE criterion; eligible110..300 every10; earliest exact tie; no warmup selection for either arm',
    methodSelection='mean selected development VAL criterion over both fixed seeds; ties prefer method order',
    checkpointPolicy='save selected and fixed final300; final metrics diagnostic only, never replace selected based on another metric',
    classificationThreshold=.5,ranking=prior.SPEC['ranking'],
    normalizationRefit=False,featureChanges=False,hyperparameterSearch=False,threads=1,device='cpu',deterministic=True,
    comparisonMeaning='matched optimizer update count, not identical objective exposure, active-head Adam step counts, FLOPs or runtime',
    diagnosticGates=dict(directionalVsJoint='strictly higher mean success-time pair concordance AND lower regret; balanced accuracy not lower',
        captureVsJoint='strictly higher mean balanced accuracy; success-time pair concordance not lower and time MAE not higher',
        statisticalSuperiorityClaim=False,automaticWebPromotion=False),
    validationReuse='same36 development VAL already reused, not an independent test; no gradient or normalization fit',
    physicalRuns=0,testOpeningAuthorized=False,webReplacementAuthorized=False,formalTrainingEligible=False)
CODE=['ml/staged_physical_development.py','ml/train_staged_physical_development.py','scripts/run-staged-physical-development.mjs']


def run_ids():return [f'{m}-{s}' for s in SEEDS for m in METHODS]


def phase(method,step):
    if method not in METHODS or isinstance(step,bool) or not isinstance(step,int) or not 1<=step<=300:raise ValueError('P54AB method/step scope')
    return 'capture-warmup' if method==METHODS[1] and step<=100 else 'full-multitask'


def load_data():
    with learn.train_only_guard():
        learn.load_plan(DIAG);prior.audit.pin(DIAG,'result-manifest.json');prior.audit.pin(QA,'output-manifest.json')
        q=base.read(ROOT/QA/'verification-report.json')
        if not q['allEngineeringChecksPassed'] or q['freshChecks']!=552 or not q['captureOnlyBothSeedsPassed'] or q['testOpened']:
            raise ValueError('P54AB AA readiness')
        for f,h in q['sourceHashes'].items():
            if base.file_sha(ROOT/f)!=h:raise ValueError('P54AB AA source drift')
    return prior.core.load_data()


def input_hashes():
    result=learn.input_hashes()
    for directory,name in [(DIAG,'result-manifest.json'),(QA,'output-manifest.json')]:
        d=ROOT/directory;m=base.read(d/name)
        for f in [name,*m['files']]:result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    d=ROOT/DIAG
    for f in ('protocol.json','protocol-manifest.json','freeze-record.json','diagnostic-admission.json','preservation-report.json'):
        result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    for rid in learn.run_ids():
        rd=d/'runs'/rid
        for f in ['run-manifest.json',*base.read(rd/'run-manifest.json')['files']]:result[(rd/f).relative_to(ROOT).as_posix()]=base.file_sha(rd/f)
    return result


def prepare():
    data=load_data();p=dict(version=VERSION,specification=SPEC,runOrder=run_ids(),inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},runtime=base.read(ROOT/learn.EXPERIMENT/'protocol.json')['runtime'],
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in prior.graph.ROLES},
        authorization=dict(source='user 继续 after P54AA staged full TRAIN120 development next step',maximumNewRuns=4,maximumOptimizerSteps=1200,
            trainingRole='train-new',validationUse='fixed development checkpoint selection only, no gradients',rawSourceFlagsRewritten=False,testOpeningAuthorized=False),
        transparency='post-diagnostic development; freeze before new fitting; not final-test evaluation',formalTrainingEligible=False)
    h=base.sha(p);directory=PARENT/h[:16]
    prior.core.immutable(directory/'protocol.json',p);prior.core.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    prior.core.immutable(directory/'development-admission.json',dict(protocolSHA256=h,authorizedRunIds=run_ids(),maximumNewRuns=4,maximumOptimizerSteps=1200,
        optimizationCandidateIds=p['splitCandidateIds']['train-new'],evaluationOnlyCandidateIds=p['splitCandidateIds']['validation-new'],
        rawSourceFlagsUnchanged=True,testOpeningAuthorized=False,formalTrainingEligible=False))
    if not (directory/'freeze-record.json').exists():
        if (directory/'runs').exists():raise ValueError('P54AB late freeze')
        prior.core.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeAnyNewTrainingRun=True,
            frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,runs=4,maximumOptimizerSteps=1200)


def load_plan(directory):
    directory=(ROOT/directory).resolve();p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (directory.parent!=PARENT.resolve() or directory.name!=h[:16] or p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids()
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54AB protocol drift')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE}:raise ValueError('P54AB input/code drift')
    data=load_data();ids={r:[g['candidateId'] for g in data[r]] for r in prior.graph.ROLES};a=base.read(directory/'development-admission.json');f=base.read(directory/'freeze-record.json')
    if (p['splitCandidateIds']!=ids or a['optimizationCandidateIds']!=ids['train-new'] or a['evaluationOnlyCandidateIds']!=ids['validation-new']
            or a['authorizedRunIds']!=run_ids() or a['maximumNewRuns']!=4 or a['maximumOptimizerSteps']!=1200 or a['protocolSHA256']!=h
            or a['testOpeningAuthorized'] or f['protocolSHA256']!=h or not f['beforeAnyNewTrainingRun']):raise ValueError('P54AB admission/freeze drift')
    return directory,h,data


def build_model(method,registry):
    if method not in METHODS:raise ValueError('P54AB unknown method')
    return prior.build_model(prior.BASELINE,registry)


def objective(out,batch,pairs,method,step):
    state=phase(method,step)
    if len(batch['candidateId'])!=120 or len(set(batch['candidateId']))!=120 or set(batch['reservedRole'])!={'train-new'}:
        raise ValueError('P54AB exact TRAIN120 objective')
    if any(p.get('reservedRole','train-new')!='train-new' for p in pairs):raise ValueError('P54AB non-TRAIN pairs forbidden')
    if not batch['classificationLossMask'][:,0].all() or any(not torch.isfinite(v).all() for v in out.values()):raise ValueError('P54AB unavailable label/nonfinite output')
    capture=F.binary_cross_entropy_with_logits(out['capture'],batch['classification'][:,0].float())
    if state=='capture-warmup':
        return capture,dict(phase=state,trainingCaptureBCE=float(capture.detach()),trainingTaskLoss=None,trainingSuccessPairLoss=None,trainingCaptureContrastLoss=None)
    loss,detail=prior.objective(out,batch,pairs,'ordered-component-contrast')
    return loss,dict(**detail,phase=state,trainingCaptureBCE=float(capture.detach()))


def measure(model,data):
    rows={r:prior.core.predictions(model,data[r]) for r in prior.graph.ROLES}
    return {r:prior.evaluate(rows[r],data[r],data['pairs'][r]) for r in prior.graph.ROLES},rows


def train_one(data,method,seed):
    if method not in METHODS or seed not in SEEDS:raise ValueError('P54AB unregistered training run')
    prior.core.configure();torch.manual_seed(seed);batch=prior.graph.collate(data['train-new'].graphs);prior.ordered.validate_sequence_batch(batch)
    model=build_model(method,data['train-new'].registry);initial=prior.audit.spatial.batch_hash(model.state_dict())
    source=next(b for b in prior.baseline_bindings() if b['seed']==seed)
    if initial!=prior.audit.sha_metadata(ROOT/source['runDirectory']/'report.json','initialTensorStateSHA256'):raise ValueError('P54AB initial state differs from control')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);history=[];best=None;best_step=None;score=float('inf');unused_by_phase={}
    for step in range(1,301):
        model.train();optimizer.zero_grad(set_to_none=True);loss,detail=objective(model(batch),batch,data['pairs']['train-new'],method,step)
        if not torch.isfinite(loss):raise ValueError('P54AB nonfinite loss')
        loss.backward();unused=sorted(n for n,p in model.named_parameters() if p.grad is None)
        expected=SPEC['warmupUnusedHeads'] if detail['phase']=='capture-warmup' else []
        if unused!=expected or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('P54AB unused-head/nonfinite gradient mismatch')
        unused_by_phase[detail['phase']]=unused;optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('P54AB nonfinite weights')
        criterion=None
        if step in EVALUATION_STEPS:
            rows=prior.core.predictions(model,data['validation-new']);criterion=prior.core.metrics.selection_criterion(rows,data['validation-new'].graphs)
            if criterion['value']<score:score=criterion['value'];best=copy.deepcopy(model.state_dict());best_step=step
        history.append(dict(step=step,trainingLoss=float(loss.detach()),**detail,validationCriterion=criterion,finiteActiveGradients=True))
        if step in (1,50,100,101,150,200,250,300):print(f'P54AB {method} seed={seed} step={step}/300 phase={detail["phase"]} loss={float(loss.detach()):.5f}',file=__import__('sys').stderr,flush=True)
    final_state=copy.deepcopy(model.state_dict());final_hash=prior.audit.spatial.batch_hash(final_state);final,final_rows=measure(model,data)
    model.load_state_dict(best);selected_hash=prior.audit.spatial.batch_hash(best);selected,selected_rows=measure(model,data)
    if initial==selected_hash:raise ValueError('P54AB selected state unchanged')
    report=dict(method=method,seed=seed,steps=300,optimizerSteps=300,optimizationGraphs=120,validationGradientSteps=0,validationSelectionEvaluations=20,
        captureOnlySteps=100 if method==METHODS[1] else 0,fullMultitaskSteps=200 if method==METHODS[1] else 300,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=selected_hash,finalTensorStateSHA256=final_hash,
        selectedStep=best_step,finalStep=300,parameterCount=sum(p.numel() for p in model.parameters()),unusedByPhase=unused_by_phase,
        gradientsFinite=True,optimizerInstances=1,optimizerResetCount=0,train=selected['train-new'],validation=selected['validation-new'],
        finalTrain=final['train-new'],finalValidation=final['validation-new'],testOpened=False,formalTrainingEligible=False)
    return best,final_state,report,history,selected_rows,final_rows


def verify_run(directory,h,data,method,seed):
    m=base.read(directory/'run-manifest.json');expected={'claim.json','selected.pt','final.pt','report.json','learning-curves.json',
        'selected-train-predictions.jsonl','selected-validation-predictions.jsonl','final-train-predictions.jsonl','final-validation-predictions.jsonl'}
    if m['protocolSHA256']!=h or m['method']!=method or m['seed']!=seed or set(m['files'])!=expected:raise ValueError('P54AB run identity/files')
    for f,v in m['files'].items():
        if base.file_sha(directory/f)!=v:raise ValueError('P54AB output drift')
    r=base.read(directory/'report.json');curve=base.read(directory/'learning-curves.json');eligible=[c for c in curve if c['validationCriterion'] is not None]
    if (r['method']!=method or r['seed']!=seed or r['optimizerSteps']!=300 or r['validationGradientSteps']!=0 or r['optimizerInstances']!=1 or r['optimizerResetCount']!=0
            or len(curve)!=300 or [c['step'] for c in curve]!=list(range(1,301)) or [c['step'] for c in eligible]!=list(EVALUATION_STEPS)
            or min(eligible,key=lambda c:(c['validationCriterion']['value'],c['step']))['step']!=r['selectedStep']):raise ValueError('P54AB fixed budget/selection')
    for c in curve:
        if c['phase']!=phase(method,c['step']) or not c['finiteActiveGradients']:raise ValueError('P54AB phase/gradient drift')
        expected_loss=c['trainingCaptureBCE'] if c['phase']=='capture-warmup' else c['trainingTaskLoss']+.1*c['trainingSuccessPairLoss']+.1*c['trainingCaptureContrastLoss']
        if abs(c['trainingLoss']-expected_loss)>4e-6:raise ValueError('P54AB loss integration')
        if c['phase']=='full-multitask' and (c['successPairs']!=27 or c['successComponents']!=9 or c['captureContrastPairs']!=9):raise ValueError('P54AB original TRAIN pair coverage')
    model=build_model(method,data['train-new'].registry)
    for state,step,key,prefix in [('selected',r['selectedStep'],'selectedTensorStateSHA256',''),('final',300,'finalTensorStateSHA256','final')]:
        ck=torch.load(directory/(state+'.pt'),map_location='cpu',weights_only=True)
        if ck['protocolSHA256']!=h or ck['method']!=method or ck['seed']!=seed or ck['step']!=step or prior.audit.spatial.batch_hash(ck['stateDict'])!=r[key]:raise ValueError('P54AB checkpoint binding')
        model.load_state_dict(ck['stateDict']);metrics,rows=measure(model,data)
        for role,name in [('train-new','train'),('validation-new','validation')]:
            target=(prefix+name.title()) if prefix else name
            if metrics[role]!=r[target] or b''.join(base.encode(p) for p in rows[role])!=(directory/(state+'-'+name+'-predictions.jsonl')).read_bytes():raise ValueError('P54AB predictions/metrics reproduction')
    return r


def aggregate(reports):
    def stats(values):
        mean=sum(values)/len(values);return dict(values=values,mean=mean,populationStd=math.sqrt(sum((v-mean)**2 for v in values)/len(values)))
    extract={'criterion':lambda r:r['selectionCriterion']['value'],'balancedAccuracy':lambda r:r['capture']['BalancedAccuracy'],
        'accuracy':lambda r:r['capture']['Accuracy'],'ROC_AUC':lambda r:r['capture']['ROCAUC'],
        'successfulTimeMAE':lambda r:r['successfulEffectiveMotionTime']['MAE'],
        'pairConcordance':lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda r:r['routeSelection']['top1CaptureRate'],'top3AnyCaptureRate':lambda r:r['routeSelection']['top3AnyCaptureRate'],
        'meanRegretSeconds':lambda r:r['routeSelection']['meanRegretSeconds'],
        'captureContrastConcordance':lambda r:r['captureContrastPairs']['concordance']}
    comp={m:{k:stats([fn(r['validation']) for r in reports if r['method']==m]) for k,fn in extract.items()} for m in METHODS}
    get=lambda m,k:comp[m][k]['mean'];a,b=METHODS[1],METHODS[0]
    gates=dict(directionalVsJoint=get(a,'pairConcordance')>get(b,'pairConcordance') and get(a,'meanRegretSeconds')<get(b,'meanRegretSeconds') and get(a,'balancedAccuracy')>=get(b,'balancedAccuracy'),
        captureVsJoint=get(a,'balancedAccuracy')>get(b,'balancedAccuracy') and get(a,'pairConcordance')>=get(b,'pairConcordance') and get(a,'successfulTimeMAE')<=get(b,'successfulTimeMAE'))
    selected=min(METHODS,key=lambda m:(get(m,'criterion'),METHODS.index(m)))
    return dict(version=VERSION,comparisons=comp,validationSelectedMethod=selected,representativeSeed=SEEDS[0],diagnosticGates=gates,
        meanDifferencesStagedMinusJoint={k:get(a,k)-get(b,k) for k in extract},
        representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]},newTrainingRuns=4,newOptimizerSteps=1200,
        statisticalSuperiorityEstablished=False,webPromotionAuthorized=False,testOpened=False,formalTrainingEligible=False,
        limitations=['reused VAL36 is development selection, not independent final testing','only6 useful success-time VAL pairs in2 components,2 seeds not significance evidence',
            'equal300 optimizer updates, different objective exposure and active-head Adam history; not unique causal attribution',
            'selected endpoint and fixed final300 are both reported; final metrics cannot change selected checkpoint',
            'finite pre-generated pools, not online-search performance or a global optimum'])


def train(directory,verify_only=False):
    directory,h,data=load_plan(directory);reports=[];new_steps=0;new_runs=0
    for seed in SEEDS:
        for method in METHODS:
            rd=directory/'runs'/f'{method}-{seed}'
            if (rd/'run-manifest.json').exists():reports.append(verify_run(rd,h,data,method,seed));continue
            if verify_only:raise ValueError('P54AB incomplete run; verification cannot fit')
            if (rd/'claim.json').exists():raise ValueError('P54AB interrupted claim needs review; no automatic repeat')
            prior.core.immutable(rd/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=300,startedAtUtc=datetime.now(timezone.utc).isoformat()))
            best,final,r,curve,selected_rows,final_rows=train_one(data,method,seed);files={'report.json':base.encode(r),'learning-curves.json':base.encode(curve)}
            for name,state,step in [('selected',best,r['selectedStep']),('final',final,300)]:
                buffer=io.BytesIO();torch.save(dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,step=step,stateDict=state,developmentOnly=True,formalTrainingEligible=False),buffer)
                files[name+'.pt']=buffer.getvalue()
            for state,rows in [('selected',selected_rows),('final',final_rows)]:
                for role,name in [('train-new','train'),('validation-new','validation')]:files[state+'-'+name+'-predictions.jsonl']=b''.join(base.encode(p) for p in rows[role])
            for f,b in files.items():prior.core.immutable(rd/f,b)
            prior.core.immutable(rd/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,files={f:base.file_sha(rd/f) for f in list(files)+['claim.json']}))
            reports.append(verify_run(rd,h,data,method,seed));new_runs+=1;new_steps+=300
    result=aggregate(reports);method=result['validationSelectedMethod'];seed=SEEDS[0];r=next(r for r in reports if r['method']==method and r['seed']==seed)
    ck=directory/'runs'/f'{method}-{seed}'/'selected.pt'
    frozen=dict(version=VERSION,protocolSHA256=h,method=method,representativeSeed=seed,step=r['selectedStep'],checkpoint=ck.relative_to(ROOT).as_posix(),
        checkpointSHA256=base.file_sha(ck),classificationThreshold=.5,developmentOnly=True,webReplacement=False,testOpened=False,formalTrainingEligible=False)
    files={'comparison-report.json':base.encode(result),'frozen-selection.json':base.encode(frozen)}
    for f,b in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54AB missing aggregate')
        prior.core.immutable(directory/f,b)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files},runs={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54AB missing manifest')
    prior.core.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedRuns=4,newRunsThisInvocation=new_runs,optimizerStepsThisInvocation=new_steps,
        totalNewOptimizerSteps=1200,selectedMethod=method,representativeSeed=seed,testOpened=False,webModelReplaced=False,formalTrainingEligible=False)
