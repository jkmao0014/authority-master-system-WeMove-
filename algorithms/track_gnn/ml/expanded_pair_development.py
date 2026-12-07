"""P54-AE bounded original74/expanded108 training; immutable separate admission."""
import copy
import io
import math
from datetime import datetime,timezone
import torch
import expanded_pair_supervision as interface
import staged_physical_development as ab
import unified_physical_graph as base

ROOT=base.ROOT
z=ab.prior
core=z.core
VERSION='physical120-expanded-pair-development-p54ae-v1'
INTERFACE='output/expanded-pair-supervision/p54ad-v1/599ed7a42f5e8ed2'
QA='output/expanded-pair-supervision-qa/p54ad-v1/2026-10-24T02-49-25-358Z'
PARENT=ROOT/'ml/experiments/observed-validation-development/p54ae-v1'
METHODS=interface.ARMS
SEEDS=(20261024,20261025)
EVALUATION_STEPS=tuple(range(110,301,10))
SPEC=dict(**interface.SPEC['futureComparison'],batchSize=120,fullBatch=True,
    batchOrder='one TRAIN-only shuffled full batch per seed, fixed for300updates; generator independent from model initialization; same in both arms',
    loss=interface.SPEC['loss'],pairCounts={'original74':dict(success=27,capture=9),'expanded108':dict(success=34,capture=16)},
    pointwiseLossChanges=False,normalizationRefit=False,featureChanges=False,hyperparameterSearch=False,
    classificationThreshold=.5,routeRanking=core.SPEC['ranking'],representativeSeed=SEEDS[0],
    methodSelection='mean selected development criterion over both seeds; exact ties prefer original74',
    reportTrainPairs='both methods evaluated on original74 common TRAIN pairs; expanded-supervision counts reported separately',
    parameterCount=23986,threads=1,device='cpu',deterministic=True,
    diagnosticGate='expanded108 strictly higher common VAL success-time pair concordance AND lower regret AND capture balanced accuracy not lower',
    physicalRuns=0,testOpeningAuthorized=False,webReplacementAuthorized=False,formalTrainingEligible=False)
CODE=['ml/expanded_pair_development.py','ml/train_expanded_pair_development.py','scripts/run-expanded-pair-development.mjs']


def run_ids():return [f'{m}-{s}' for s in SEEDS for m in METHODS]


def load_data():
    # AD authorization stays false; the new experiment has its own bounded admission.
    with ab.learn.train_only_guard():
        interface.frozen_source();z.audit.pin(INTERFACE,'output-manifest.json');z.audit.pin(QA,'output-manifest.json')
        q=base.read(ROOT/QA/'verification-report.json');p=base.read(ROOT/INTERFACE/'protocol.json')
        if not q['allEngineeringChecksPassed'] or q['freshChecks']!=1216 or q['testOpened']:raise ValueError('P54AE AD QA gate')
        for f,h in q['sourceHashes'].items():
            if base.file_sha(ROOT/f)!=h:raise ValueError('P54AE AD implementation drift')
        if p['specification']!=interface.SPEC or p['version']!=interface.VERSION or base.sha(p)!=base.file_sha(ROOT/INTERFACE/'protocol.json'):
            raise ValueError('P54AE AD protocol drift')
        for f,h in {**p['inputHashes'],**p['codeHashes']}.items():
            if base.file_sha(ROOT/f)!=h:raise ValueError('P54AE AD input/code drift')
    data=core.load_data();admission=base.read(ROOT/INTERFACE/'interface-admission.json')
    if [g['candidateId'] for g in data['train-new']]!=admission['trainCandidateIds'] or admission['trainingAuthorized']:
        raise ValueError('P54AE original interface ownership')
    interface.ac.provenance_audit(data['train-new'])
    data['overlays']={m:interface.TrainPairOverlay(data['train-new'],base.read(ROOT/INTERFACE/(m+'-pairs.json')),m) for m in METHODS}
    return data


def input_hashes():
    result=core.input_hashes()
    for d,name in [(INTERFACE,'output-manifest.json'),(QA,'output-manifest.json')]:
        for f in [name,*base.read(ROOT/d/name)['files']]:result[d+'/'+f]=base.file_sha(ROOT/d/f)
    return result


def prepare():
    data=load_data();p=dict(version=VERSION,specification=SPEC,runOrder=run_ids(),inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},runtime=base.read(ROOT/interface.ac.EXPERIMENT/'protocol.json')['runtime'],
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in z.graph.ROLES},
        authorization=dict(source='user 继续 after P54AD and explicit next-step two-arm two-seed equal-budget training',
            maximumNewRuns=4,maximumOptimizerSteps=1200,trainRole='train-new',validationUse='checkpoint selection only; no gradients or fitting',
            rawSourceFlagsRewritten=False,testOpeningAuthorized=False,formalTrainingEligible=False),
        transparency='reused development VAL36; not blind independent evaluation; no web replacement',formalTrainingEligible=False)
    h=base.sha(p);directory=PARENT/h[:16]
    core.immutable(directory/'protocol.json',p);core.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    core.immutable(directory/'development-admission.json',dict(protocolSHA256=h,authorizedRunIds=run_ids(),maximumNewRuns=4,maximumOptimizerSteps=1200,
        optimizationCandidateIds=p['splitCandidateIds']['train-new'],evaluationOnlyCandidateIds=p['splitCandidateIds']['validation-new'],
        sourceInterfaceTrainingFlagUnchanged=True,rawSourceFlagsUnchanged=True,testOpeningAuthorized=False,formalTrainingEligible=False))
    if not (directory/'freeze-record.json').exists():
        if (directory/'runs').exists():raise ValueError('P54AE late freeze')
        core.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,frozenAtUtc=datetime.now(timezone.utc).isoformat(),beforeAnyNewTraining=True,formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,runs=4,maximumOptimizerSteps=1200)


def load_plan(directory):
    directory=(ROOT/directory).resolve();p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (directory.parent!=PARENT.resolve() or directory.name!=h[:16] or p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids()
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54AE protocol scope')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE}:raise ValueError('P54AE input or implementation drift')
    a=base.read(directory/'development-admission.json');f=base.read(directory/'freeze-record.json');data=load_data()
    ids={r:[g['candidateId'] for g in data[r]] for r in z.graph.ROLES}
    if (p['splitCandidateIds']!=ids or a['optimizationCandidateIds']!=ids['train-new'] or a['evaluationOnlyCandidateIds']!=ids['validation-new']
            or a['protocolSHA256']!=h or a['authorizedRunIds']!=run_ids() or a['maximumNewRuns']!=4 or a['maximumOptimizerSteps']!=1200
            or not a['sourceInterfaceTrainingFlagUnchanged'] or not a['rawSourceFlagsUnchanged'] or a['testOpeningAuthorized']
            or f['protocolSHA256']!=h or not f['beforeAnyNewTraining']):raise ValueError('P54AE execution admission')
    return directory,h,data


def build_model(method,registry):
    if method not in METHODS:raise ValueError('P54AE unregistered method')
    return z.ordered.build_model('ordered-gnn-pair',registry)


def measure(model,data):
    rows={r:core.predictions(model,data[r]) for r in z.graph.ROLES}
    return {r:z.evaluate(rows[r],data[r],data['pairs'][r]) for r in z.graph.ROLES},rows


def train_one(data,method,seed):
    if method not in METHODS or isinstance(seed,bool) or seed not in SEEDS:raise ValueError('P54AE unregistered run')
    core.configure();overlay=data['overlays'][method];batch=next(iter(overlay.loader(seed)))
    z.ordered.validate_sequence_batch(batch);torch.manual_seed(seed);model=build_model(method,data['train-new'].registry)
    initial=z.audit.spatial.batch_hash(model.state_dict());source=next(b for b in z.baseline_bindings() if b['seed']==seed)
    if initial!=z.audit.sha_metadata(ROOT/source['runDirectory']/'report.json','initialTensorStateSHA256'):raise ValueError('P54AE fresh initialization drift')
    if sum(p.numel() for p in model.parameters())!=23986:raise ValueError('P54AE architecture drift')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);best=None;best_step=None;score=float('inf');history=[]
    for step in range(1,301):
        model.train();optimizer.zero_grad(set_to_none=True);loss,detail=overlay.objective(model(batch),batch)
        if not torch.isfinite(loss):raise ValueError('P54AE nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('P54AE nonfinite or unused gradients')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('P54AE nonfinite parameters')
        criterion=None
        if step in EVALUATION_STEPS:
            rows=core.predictions(model,data['validation-new']);criterion=core.metrics.selection_criterion(rows,data['validation-new'].graphs)
            if criterion['value']<score:best=copy.deepcopy(model.state_dict());best_step=step;score=criterion['value']
        history.append(dict(step=step,trainingLoss=float(loss.detach()),**detail,validationCriterion=criterion,finiteGradients=True))
        if step in (1,50,100,150,200,250,300):print(f'P54AE {method} seed={seed} step={step}/300 loss={float(loss.detach()):.5f}',file=__import__('sys').stderr,flush=True)
    final_state=copy.deepcopy(model.state_dict());final_hash=z.audit.spatial.batch_hash(final_state);final,final_rows=measure(model,data)
    model.load_state_dict(best);selected_hash=z.audit.spatial.batch_hash(best);selected,selected_rows=measure(model,data)
    if selected_hash==initial:raise ValueError('P54AE unchanged selected weights')
    report=dict(method=method,seed=seed,optimizerSteps=300,optimizationGraphs=120,validationGradientSteps=0,validationSelectionEvaluations=20,
        optimizerInstances=1,optimizerResetCount=0,parameterCount=23986,selectedStep=best_step,finalStep=300,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=selected_hash,finalTensorStateSHA256=final_hash,
        batchOrderSHA256=base.sha(batch['candidateId']),trainingPairCoverage=interface.coverage(overlay.pairs),gradientsFinite=True,
        train=selected['train-new'],validation=selected['validation-new'],finalTrain=final['train-new'],finalValidation=final['validation-new'],
        evaluationTrainPairPolicy='original74 common pairs for both methods',testOpened=False,formalTrainingEligible=False)
    return best,final_state,report,history,selected_rows,final_rows


def verify_run(directory,h,data,method,seed):
    m=base.read(directory/'run-manifest.json');expected={'claim.json','selected.pt','final.pt','report.json','learning-curves.json',
        'selected-train-predictions.jsonl','selected-validation-predictions.jsonl','final-train-predictions.jsonl','final-validation-predictions.jsonl'}
    if m['protocolSHA256']!=h or m['method']!=method or m['seed']!=seed or set(m['files'])!=expected:raise ValueError('P54AE run identity')
    for f,v in m['files'].items():
        if base.file_sha(directory/f)!=v:raise ValueError('P54AE run artifact drift')
    r=base.read(directory/'report.json');curve=base.read(directory/'learning-curves.json');eligible=[c for c in curve if c['validationCriterion'] is not None]
    batch=next(iter(data['overlays'][method].loader(seed)))
    if (r['method']!=method or r['seed']!=seed or r['optimizerSteps']!=300 or r['optimizationGraphs']!=120 or r['validationGradientSteps']!=0
            or r['optimizerInstances']!=1 or r['optimizerResetCount']!=0 or r['parameterCount']!=23986 or r['batchOrderSHA256']!=base.sha(batch['candidateId'])
            or r['trainingPairCoverage']!=interface.coverage(data['overlays'][method].pairs) or len(curve)!=300
            or [c['step'] for c in curve]!=list(range(1,301)) or [c['step'] for c in eligible]!=list(EVALUATION_STEPS)
            or min(eligible,key=lambda c:(c['validationCriterion']['value'],c['step']))['step']!=r['selectedStep']):raise ValueError('P54AE fixed budget/coverage/selection')
    expected_counts=SPEC['pairCounts'][method]
    for c in curve:
        if (not c['finiteGradients'] or c['successPairs']!=expected_counts['success'] or c['captureContrastPairs']!=expected_counts['capture']
                or c['successComponents']!=9 or c['captureContrastComponents']!=6
                or abs(c['trainingLoss']-(c['trainingTaskLoss']+.1*c['trainingSuccessPairLoss']+.1*c['trainingCaptureContrastLoss']))>4e-6):
            raise ValueError('P54AE curve loss/count/gradient drift')
    model=build_model(method,data['train-new'].registry)
    for state,step,key,prefix in [('selected',r['selectedStep'],'selectedTensorStateSHA256',''),('final',300,'finalTensorStateSHA256','final')]:
        ck=torch.load(directory/(state+'.pt'),map_location='cpu',weights_only=True)
        if ck['protocolSHA256']!=h or ck['method']!=method or ck['seed']!=seed or ck['step']!=step or z.audit.spatial.batch_hash(ck['stateDict'])!=r[key]:raise ValueError('P54AE checkpoint binding')
        model.load_state_dict(ck['stateDict']);metrics,rows=measure(model,data)
        for role,name in [('train-new','train'),('validation-new','validation')]:
            target=prefix+name.title() if prefix else name
            if metrics[role]!=r[target] or b''.join(base.encode(p) for p in rows[role])!=(directory/(state+'-'+name+'-predictions.jsonl')).read_bytes():
                raise ValueError('P54AE prediction or metric reproduction')
    return r


def aggregate(reports):
    if len(reports)!=4 or {(r['method'],r['seed']) for r in reports}!={(m,s) for s in SEEDS for m in METHODS}:raise ValueError('P54AE exact four reports')
    def stats(v):
        mean=sum(v)/len(v);return dict(values=v,mean=mean,populationStd=math.sqrt(sum((n-mean)**2 for n in v)/len(v)))
    extract={'criterion':lambda r:r['selectionCriterion']['value'],'balancedAccuracy':lambda r:r['capture']['BalancedAccuracy'],
        'accuracy':lambda r:r['capture']['Accuracy'],'ROC_AUC':lambda r:r['capture']['ROCAUC'],
        'successfulTimeMAE':lambda r:r['successfulEffectiveMotionTime']['MAE'],
        'pairConcordance':lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda r:r['routeSelection']['top1CaptureRate'],'top3AnyCaptureRate':lambda r:r['routeSelection']['top3AnyCaptureRate'],
        'meanRegretSeconds':lambda r:r['routeSelection']['meanRegretSeconds'],'captureContrastConcordance':lambda r:r['captureContrastPairs']['concordance']}
    comparisons={m:{k:stats([fn(r['validation']) for r in reports if r['method']==m]) for k,fn in extract.items()} for m in METHODS}
    get=lambda m,k:comparisons[m][k]['mean'];a,b=METHODS[1],METHODS[0]
    selected=min(METHODS,key=lambda m:(get(m,'criterion'),METHODS.index(m)))
    return dict(version=VERSION,comparisons=comparisons,validationSelectedMethod=selected,representativeSeed=SEEDS[0],
        meanDifferencesExpandedMinusOriginal={k:get(a,k)-get(b,k) for k in extract},
        diagnosticGates=dict(directionalVsOriginal=get(a,'pairConcordance')>get(b,'pairConcordance') and get(a,'meanRegretSeconds')<get(b,'meanRegretSeconds') and get(a,'balancedAccuracy')>=get(b,'balancedAccuracy')),
        representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]},newTrainingRuns=4,newOptimizerSteps=1200,
        statisticalSuperiorityEstablished=False,webPromotionAuthorized=False,testOpened=False,formalTrainingEligible=False,
        limitations=['VAL36 reused development only, not independent testing','6 useful VAL time pairs in2 components;2 seeds are not significance evidence',
            'TRAIN120 remains unchanged; extra pairs are correlated relationships, not new independent routes',
            'same300updates and same initialization/batch; different pair-processing costs, not equal FLOPs/runtime',
            'fixed final300 is diagnostic only; does not override selected checkpoint; no online search or global-optimality claim'])


def train(directory,verify_only=False):
    directory,h,data=load_plan(directory);reports=[];new_runs=0;new_steps=0
    for seed in SEEDS:
        for method in METHODS:
            rd=directory/'runs'/f'{method}-{seed}'
            if (rd/'run-manifest.json').exists():reports.append(verify_run(rd,h,data,method,seed));continue
            if verify_only:raise ValueError('P54AE incomplete run; verify cannot train')
            if (rd/'claim.json').exists():raise ValueError('P54AE interrupted claim requires review; no automatic repeat')
            core.immutable(rd/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=300,startedAtUtc=datetime.now(timezone.utc).isoformat()))
            best,final,r,curve,selected_rows,final_rows=train_one(data,method,seed)
            files={'report.json':base.encode(r),'learning-curves.json':base.encode(curve)}
            for name,state,step in [('selected',best,r['selectedStep']),('final',final,300)]:
                buffer=io.BytesIO();torch.save(dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,step=step,stateDict=state,developmentOnly=True,formalTrainingEligible=False),buffer)
                files[name+'.pt']=buffer.getvalue()
            for state,rows in [('selected',selected_rows),('final',final_rows)]:
                for role,name in [('train-new','train'),('validation-new','validation')]:files[state+'-'+name+'-predictions.jsonl']=b''.join(base.encode(p) for p in rows[role])
            for f,v in files.items():core.immutable(rd/f,v)
            core.immutable(rd/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,files={f:base.file_sha(rd/f) for f in [*files,'claim.json']}))
            reports.append(verify_run(rd,h,data,method,seed));new_runs+=1;new_steps+=300
    result=aggregate(reports);method=result['validationSelectedMethod'];seed=SEEDS[0];r=next(r for r in reports if r['method']==method and r['seed']==seed)
    ck=directory/'runs'/f'{method}-{seed}'/'selected.pt'
    frozen=dict(version=VERSION,protocolSHA256=h,method=method,representativeSeed=seed,step=r['selectedStep'],checkpoint=ck.relative_to(ROOT).as_posix(),
        checkpointSHA256=base.file_sha(ck),classificationThreshold=.5,developmentOnly=True,webReplacement=False,testOpened=False,formalTrainingEligible=False)
    files={'comparison-report.json':result,'frozen-selection.json':frozen}
    for f,v in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54AE missing aggregate')
        core.immutable(directory/f,v)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files},runs={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54AE missing result manifest')
    core.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedRuns=4,newRunsThisInvocation=new_runs,optimizerStepsThisInvocation=new_steps,
        totalNewOptimizerSteps=1200,selectedMethod=method,representativeSeed=seed,newPhysicalRuns=0,testOpened=False,webModelReplaced=False,formalTrainingEligible=False)
