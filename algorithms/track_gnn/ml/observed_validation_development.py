"""P54-V: six preregistered CPU development runs; sealed test has no reader."""
import copy
import io
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import torch
import unified_physical_graph as base
import observed_validation_graph as graph
from observed_validation_dataset import ObservedValidationDataset, load_artifacts
from convert_observed_validation import validate_pairs
import horizon120_development as metrics

ROOT = base.ROOT
VERSION = 'physical120-validation36-development-p54v-v1'
GRAPH = ROOT / 'ml/data/observed-validation-graph/p54u-v1/9c65047325a2f4d3'
GRAPH_HASH = '9c65047325a2f4d336d35e0eebbe7b18fcd37413595b7e498468e1afa1ad1804'
QA = ROOT / 'output/observed-validation-graph-qa/p54u-v1/2026-10-23T16-02-10-732Z'
PARENT = ROOT / 'ml/experiments/observed-validation-development/p54v-v1'
METHODS = ('global-mlp', 'edge-gnn', 'edge-gnn-pair')
SEEDS = (20261024, 20261025)
SPEC = dict(epochs=60, batchSize=120, optimizer='Adam', learningRate=.001, weightDecay=0., hidden=24,
    methods=list(METHODS), seeds=list(SEEDS), representativeSeed=SEEDS[0], device='cpu', threads=1, deterministic=True,
    graphArchitecture='unchanged P54U one-round edge-message GNN with separate entity/ordered-visit pooling',
    loss='sum of4 masked standardized MSE + capture BCE +0.1 failure CE',
    pairWeight=.1, pairLoss='softplus(-true sign*predicted standardized successful-time difference)',
    pairSource='TRAIN74 static pairs, both captured and true successful-time gap >=0.5 seconds:27 useful',
    epochSelection='validation capture BCE + successful-time standardized MSE; minimum; earliest exact tie',
    architectureSelection='mean selected validation criterion across both fixed seeds; tie prefers method order',
    classificationThreshold=.5, ranking='captureProbability * max(predictedSuccessfulEffectiveMotionTime,0); stable candidateId ties',
    maximumTrainingRuns=6, maximumOptimizerSteps=360, fullBatch=True,
    computeParity='same full-batch optimizer step counts; model FLOPs and runtime are not equal',
    normalizationRefit=False, hyperparameterSearch=False, testOpeningAuthorized=False,
    webModelReplacement=False, physicalRuns=0, formalTrainingEligible=False)
CODE = ['ml/observed_validation_development.py', 'ml/train_observed_validation_development.py',
        'scripts/run-observed-validation-development.mjs', 'ml/horizon120_development.py']


def configure():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)


def immutable(path, value):
    metrics.immutable(path, base.encode(value) if not isinstance(value, (bytes, str)) else value)


def run_ids(): return [f'{method}-{seed}' for seed in SEEDS for method in METHODS]


def load_data():
    configure()
    _, context, _, _, _ = load_artifacts(GRAPH)
    if base.file_sha(GRAPH/'context.json') != GRAPH_HASH:
        raise ValueError('P54V frozen graph context')
    qm = base.read(QA/'output-manifest.json'); q = base.read(QA/'verification-report.json')
    for f,h in qm['files'].items():
        if base.file_sha(QA/f) != h: raise ValueError('P54V prerequisite QA hash')
    if not q['allEngineeringChecksPassed'] or q['freshChecks'] != 308 or q['testOpened']:
        raise ValueError('P54V prerequisite QA readiness')
    for f,h in q['sourceHashes'].items():
        if base.file_sha(ROOT/f) != h: raise ValueError('P54V prerequisite code drift')
    data = {r:ObservedValidationDataset(GRAPH,r) for r in graph.ROLES}
    if [len(data[r]) for r in graph.ROLES] != [120,36]: raise ValueError('P54V fixed split sizes')
    for key in ('candidateId','taskFamilyId','routeFamilyId','routeLineageId','structuralRootId','poolId','componentId'):
        if {g[key] for g in data['train-new']} & {g[key] for g in data['validation-new']}:
            raise ValueError('P54V lineage leakage: '+key)
    gs = data['train-new'].graphs + data['validation-new'].graphs
    data['pairs'] = {r:base.read(GRAPH/('train-pairs.json' if r=='train-new' else 'validation-pairs.json')) for r in graph.ROLES}
    for r in graph.ROLES: validate_pairs(data['pairs'][r],gs,r)
    data['proofs'] = {tuple(sorted(p['candidateIds'])) for p in data['pairs']['validation-new']}
    data['context'] = context
    return data


def input_hashes():
    files = [GRAPH/'data-manifest.json',QA/'output-manifest.json']
    files += [GRAPH/f for f in base.read(GRAPH/'data-manifest.json')['files']]
    files += [QA/f for f in base.read(QA/'output-manifest.json')['files']]
    return {f.relative_to(ROOT).as_posix():base.file_sha(f) for f in files}


def prepare():
    data=load_data()
    protocol=dict(version=VERSION,graphContextHash=GRAPH_HASH,specification=SPEC,runOrder=run_ids(),
        inputHashes=input_hashes(),codeHashes={f:base.file_sha(ROOT/f) for f in CODE},
        runtime=dict(python=platform.python_version(),torch=str(torch.__version__),device='cpu'),
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES},
        counts={'train-new':120,'validation-new':36,'testExported':0},
        admission=dict(kind='separate-development-only-optimization-view',rawSourceFlagsRewritten=False,
            trainingAllowedRole='train-new',validationUse='epoch/architecture selection only, never gradients',
            authorizationSource='user 继续 after P54U next-step bounded training and baselines',formalTrainingEligible=False),
        transparency='validation physical coverage already known before this protocol; frozen before any new model fitting/predictions; not blind final test',
        testOpened=False,formalTrainingEligible=False)
    h=base.sha(protocol);directory=PARENT/h[:16]
    immutable(directory/'protocol.json',protocol)
    immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    immutable(directory/'development-admission.json',dict(protocolSHA256=h,authorizedRunIds=run_ids(),
        optimizationCandidateIds=protocol['splitCandidateIds']['train-new'],evaluationOnlyCandidateIds=protocol['splitCandidateIds']['validation-new'],
        maximumOptimizerSteps=360,rawFlagsUnchanged=True,testOpeningAuthorized=False,webReplacementAuthorized=False,formalTrainingEligible=False))
    if not (directory/'freeze-record.json').exists():
        if (directory/'runs').exists(): raise ValueError('P54V cannot freeze after run artifacts')
        immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeAnyTrainingRun=True,frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,runs=6,maximumOptimizerSteps=360)


def load_plan(directory):
    directory=(ROOT/directory).resolve()
    if directory.parent != PARENT.resolve(): raise ValueError('P54V experiment scope')
    p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (h!=base.read(directory/'protocol-manifest.json')['protocolSHA256'] or directory.name!=h[:16]
            or p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids()):
        raise ValueError('P54V frozen protocol changed')
    if input_hashes()!=p['inputHashes'] or {f:base.file_sha(ROOT/f) for f in CODE}!=p['codeHashes']:
        raise ValueError('P54V input/code drift')
    freeze=base.read(directory/'freeze-record.json');admission=base.read(directory/'development-admission.json')
    if (freeze['protocolSHA256']!=h or not freeze['beforeAnyTrainingRun'] or admission['protocolSHA256']!=h
            or admission['authorizedRunIds']!=run_ids() or admission['maximumOptimizerSteps']!=360 or admission['testOpeningAuthorized']):
        raise ValueError('P54V admission/freeze')
    data=load_data()
    ids={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES}
    if (p['splitCandidateIds']!=ids or admission['optimizationCandidateIds']!=ids['train-new']
            or admission['evaluationOnlyCandidateIds']!=ids['validation-new']):
        raise ValueError('P54V optimization role identity')
    return directory,h,data


def build_model(method,registry):
    if method=='global-mlp': return graph.observed.Horizon120InterfaceMLP(registry,136,SPEC['hidden'])
    if method in ('edge-gnn','edge-gnn-pair'): return graph.ObservedValidationInterfaceGNN(registry,136,SPEC['hidden'])
    raise ValueError('P54V unregistered model')


def validate_predictions(rows,graphs):
    metrics.validate_predictions(rows,graphs)
    for p,g in zip(rows,graphs,strict=True):
        if p['componentId']!=g['componentId']: raise ValueError('P54V prediction component mismatch')


def predictions(model,dataset):
    if dataset.role not in graph.ROLES: raise ValueError('P54V test inference forbidden')
    batch=graph.collate(dataset.graphs);model.eval()
    with torch.no_grad(): output=model(batch)
    if any(t.requires_grad or not torch.isfinite(t).all() for t in output.values()): raise ValueError('P54V prediction finite/no-grad')
    result=[]
    for i,g in enumerate(dataset):
        std=[float(v) for v in output['regression'][i]]
        raw=[v*p['std'][0]+p['mean'][0] for v,p in zip(std,dataset.normalizer['regression'],strict=True)]
        probability=float(torch.sigmoid(output['capture'][i]))
        result.append(dict(candidateId=g['candidateId'],taskId=g['taskId'],poolId=g['poolId'],componentId=g['componentId'],
            reservedRole=dataset.role,mechanism=g['mechanism'],captureLogit=float(output['capture'][i]),captureProbability=probability,
            regressionStandardized=std,regressionRaw=raw,failureLogits=output['failure'][i].tolist(),
            predictedFailureIndex=int(output['failure'][i].argmax()),selectionValue=probability*max(raw[0],0),formalTrainingEligible=False))
    validate_predictions(result,dataset.graphs);return result


def evaluate(rows,dataset,proofs):
    validate_predictions(rows,dataset.graphs)
    result=metrics.evaluate(rows,dataset,proofs)
    # Explicit denominators/component counts prevent correlated pairs being called independent trials.
    by_id={g['candidateId']:g for g in dataset}
    useful=[(by_id[a],by_id[b]) for a,b in proofs if a in by_id and b in by_id
        and by_id[a]['labels']['regressionMask'][0] and by_id[b]['labels']['regressionMask'][0]
        and abs(by_id[a]['labels']['regressionRaw'][0]-by_id[b]['labels']['regressionRaw'][0])>=.5]
    result['coverage']=dict(graphs=len(dataset),components=len({g['componentId'] for g in dataset}),
        successTimeTargets=sum(g['labels']['regressionLossMask'][0] for g in dataset),
        usefulPairComponents=len({a['componentId'] for a,b in useful}),
        notIndependentTest=True)
    return result


def train_one(data,method,seed):
    if method not in METHODS or seed not in SEEDS: raise ValueError('P54V unregistered run')
    configure();torch.manual_seed(seed);model=build_model(method,data['train-new'].registry)
    initial=metrics.state_hash(model.state_dict());optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    batch=graph.collate(data['train-new'].graphs)
    if len(batch['candidateId'])!=120 or set(batch['reservedRole'])!={'train-new'}: raise ValueError('P54V TRAIN-only optimizer batch')
    pairs=data['pairs']['train-new'];best=None;best_score=float('inf');history=[];best_epoch=None
    for epoch in range(1,SPEC['epochs']+1):
        model.train();optimizer.zero_grad(set_to_none=True);out=model(batch)
        task_loss,_=graph.multitask_loss(out,batch)
        pair_loss,pair_count=graph.paired_time_loss(out,batch,pairs)
        loss=task_loss+(SPEC['pairWeight']*pair_loss if method=='edge-gnn-pair' else 0)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('P54V nonfinite loss/gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError('P54V nonfinite weights')
        rows=predictions(model,data['validation-new']);criterion=metrics.selection_criterion(rows,data['validation-new'].graphs)
        history.append(dict(epoch=epoch,trainingLoss=float(loss.detach()),trainingTaskLoss=float(task_loss.detach()),
            trainingPairLoss=float(pair_loss.detach()),usefulTrainPairs=pair_count,validationCriterion=criterion))
        if criterion['value']<best_score:
            best_score=criterion['value'];best=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(best)
    if metrics.state_hash(best)==initial: raise ValueError('P54V weights did not change')
    train_rows,val_rows=[predictions(model,data[r]) for r in graph.ROLES]
    report=dict(method=method,seed=seed,bestEpoch=best_epoch,epochs=60,optimizerSteps=60,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=metrics.state_hash(best),weightsChanged=True,gradientsFinite=True,
        optimizationGraphs=120,validationGradientSteps=0,pairedLossEnabled=method=='edge-gnn-pair',
        train=evaluate(train_rows,data['train-new'],{tuple(sorted(p['candidateIds'])) for p in pairs}),
        validation=evaluate(val_rows,data['validation-new'],data['proofs']),
        testOpened=False,formalTrainingEligible=False)
    return best,report,history,train_rows,val_rows


def verify_run(directory,protocol_hash,data,method,seed):
    m=base.read(directory/'run-manifest.json')
    if m['protocolSHA256']!=protocol_hash or m['method']!=method or m['seed']!=seed:
        raise ValueError('P54V run identity')
    expected={'selected.pt','report.json','learning-curves.json','train-predictions.jsonl','validation-predictions.jsonl','claim.json'}
    if set(m['files'])!=expected: raise ValueError('P54V run manifest coverage')
    for f,h in m['files'].items():
        if base.file_sha(directory/f)!=h: raise ValueError('P54V run artifact hash')
    checkpoint=torch.load(directory/'selected.pt',map_location='cpu',weights_only=True)
    report=base.read(directory/'report.json');history=base.read(directory/'learning-curves.json')
    if (checkpoint['protocolSHA256']!=protocol_hash or checkpoint['method']!=method or checkpoint['seed']!=seed
            or report['method']!=method or report['seed']!=seed or checkpoint['epoch']!=report['bestEpoch']
            or metrics.state_hash(checkpoint['stateDict'])!=report['selectedTensorStateSHA256']):
        raise ValueError('P54V checkpoint identity/hash')
    best=min(history,key=lambda row:(row['validationCriterion']['value'],row['epoch']))
    if (len(history)!=60 or [h['epoch'] for h in history]!=list(range(1,61)) or best['epoch']!=report['bestEpoch']
            or report['epochs']!=60 or report['optimizerSteps']!=60 or not report['gradientsFinite'] or report['validationGradientSteps']!=0):
        raise ValueError('P54V budget/checkpoint selection')
    model=build_model(method,data['train-new'].registry);model.load_state_dict(checkpoint['stateDict'])
    for role,name in [('train-new','train'),('validation-new','validation')]:
        rows=predictions(model,data[role]);proofs={tuple(sorted(p['candidateIds'])) for p in data['pairs'][role]}
        if b''.join(base.encode(p) for p in rows)!=(directory/(name+'-predictions.jsonl')).read_bytes():
            raise ValueError('P54V checkpoint predictions do not reproduce')
        if evaluate(rows,data[role],proofs)!=report[name]: raise ValueError('P54V metrics do not reproduce')
    return report


def constant_baseline(data):
    train,val=data['train-new'],data['validation-new'];frequency=sum(g['labels']['classificationRaw'][0] for g in train)/len(train)
    failure=Counter(g['labels']['classificationRaw'][1] for g in train).most_common(1)[0][0]
    return [dict(candidateId=g['candidateId'],taskId=g['taskId'],poolId=g['poolId'],componentId=g['componentId'],reservedRole='validation-new',
        captureProbability=frequency,captureLogit=math.log(frequency/(1-frequency)),regressionRaw=[p['mean'][0] for p in train.normalizer['regression']],
        regressionStandardized=[0.]*4,predictedFailureIndex=failure,selectionValue=frequency*train.normalizer['regression'][0]['mean'][0],formalTrainingEligible=False) for g in val]


def chord_length(g):
    # Selection proxy ONLY. No time/probability claim: straight port chords omit curves, gravity and friction.
    total=0.
    for node,row in zip(g['nodeMetadata'],g['nodeRaw'],strict=True):
        if node['kind']=='visit' and row[27] and row[28]:
            total+=math.dist(row[10:13],row[13:16])
    total+=sum(row[3] for row in g['edgeRaw'] if row[8]==1 and row[6]==1)
    return total


def aggregate(reports,data):
    fields={'criterion':lambda r:r['selectionCriterion']['value'],'accuracy':lambda r:r['capture']['Accuracy'],
        'balancedAccuracy':lambda r:r['capture']['BalancedAccuracy'],'ROC_AUC':lambda r:r['capture']['ROCAUC'],
        'successfulTimeMAE':lambda r:r[graph.REGRESSIONS[0]]['MAE'],
        'pairConcordance':lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda r:r['routeSelection']['top1CaptureRate'],'top3AnyCaptureRate':lambda r:r['routeSelection']['top3AnyCaptureRate'],
        'meanRegretSeconds':lambda r:r['routeSelection']['meanRegretSeconds']}
    def stats(vals):
        finite=[v for v in vals if v is not None]
        avg=sum(finite)/len(finite) if finite else None
        return dict(values=vals,mean=avg,populationStd=math.sqrt(sum((v-avg)**2 for v in finite)/len(finite)) if finite else None)
    comparison={m:{name:stats([fn(r['validation']) for r in reports if r['method']==m]) for name,fn in fields.items()} for m in METHODS}
    selected=min(METHODS,key=lambda m:(comparison[m]['criterion']['mean'],METHODS.index(m)))
    representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]}
    constant=constant_baseline(data);rule=copy.deepcopy(constant)
    for p,g in zip(rule,data['validation-new'],strict=True):p['selectionValue']=chord_length(g)
    result=dict(version=VERSION,comparisons=comparison,validationSelectedMethod=selected,representativeSeed=SEEDS[0],
        representatives=representatives,trainOnlyConstantBaseline=evaluate(constant,data['validation-new'],data['proofs']),
        geometryChordRule=dict(selectionOnly=True,capturePredictionAvailable=False,timePredictionAvailable=False,
            rule='sum of visit port chords + registered forward gaps, not centerline length or physical time',
            routeSelection=metrics.route_metrics(rule,data['validation-new'].graphs,data['proofs'])),
        completedTrainingRuns=len(reports),totalOptimizerSteps=sum(r['optimizerSteps'] for r in reports),
        limits=['development validation selected checkpoints and method; not independent test performance',
            'only120 train routes and36 validation routes;8 validation captures;6 useful time pairs in2 components',
            'two fixed seeds do not establish statistical significance; correlated pairs are not independent trials',
            'finite pre-generated candidate pools, not online beam search or global optimality',
            'old models, physical labels and web deployment unchanged'],testOpened=False,webModelReplaced=False,formalTrainingEligible=False)
    base.finite(result);return result,constant,rule


def train(directory,verify_only=False):
    directory,h,data=load_plan(directory);reports=[];new_steps=0;new_runs=0
    for seed in SEEDS:
        for method in METHODS:
            run_dir=directory/'runs'/f'{method}-{seed}'
            if (run_dir/'run-manifest.json').exists():
                reports.append(verify_run(run_dir,h,data,method,seed));continue
            if verify_only: raise ValueError('P54V incomplete run; verify cannot train')
            if (run_dir/'claim.json').exists(): raise ValueError('P54V interrupted run needs review; no automatic duplicate training')
            immutable(run_dir/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=60,startedAtUtc=datetime.now(timezone.utc).isoformat()))
            print(f'P54V development training {method} seed={seed}, fixed60 epochs',flush=True,file=__import__('sys').stderr)
            state,report,history,tr,vr=train_one(data,method,seed)
            checkpoint=dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,epoch=report['bestEpoch'],stateDict=state,
                developmentOnly=True,formalTrainingEligible=False)
            buffer=io.BytesIO();torch.save(checkpoint,buffer)
            files={'selected.pt':buffer.getvalue(),'report.json':base.encode(report),'learning-curves.json':base.encode(history),
                'train-predictions.jsonl':b''.join(base.encode(p) for p in tr),'validation-predictions.jsonl':b''.join(base.encode(p) for p in vr)}
            for f,b in files.items():immutable(run_dir/f,b)
            immutable(run_dir/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,
                files={f:base.file_sha(run_dir/f) for f in list(files)+['claim.json']}))
            reports.append(verify_run(run_dir,h,data,method,seed));new_steps+=60;new_runs+=1
    result,constant,rule=aggregate(reports,data)
    selected=result['validationSelectedMethod'];run_dir=directory/'runs'/f'{selected}-{SEEDS[0]}'
    frozen=dict(version=VERSION,protocolSHA256=h,method=selected,representativeSeed=SEEDS[0],
        checkpoint=(run_dir/'selected.pt').relative_to(ROOT).as_posix(),checkpointSHA256=base.file_sha(run_dir/'selected.pt'),
        epoch=representative_epoch(reports,selected),classificationThreshold=.5,graphContextHash=GRAPH_HASH,
        datasetScope='TRAIN120 optimization; VAL36 development selection; no sealed test opened',developmentOnly=True,webReplacement=False,formalTrainingEligible=False)
    files={'comparison-report.json':base.encode(result),'frozen-selection.json':base.encode(frozen),
        'constant-baseline-predictions.jsonl':b''.join(base.encode(p) for p in constant),
        'geometry-rule-selection.jsonl':b''.join(base.encode(dict(candidateId=p['candidateId'],selectionProxy=p['selectionValue'],
            capturePrediction=None,timePrediction=None,formalTrainingEligible=False)) for p in rule)}
    for f,b in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54V missing result')
        immutable(directory/f,b)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files},
        runs={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54V missing result manifest')
    immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedRuns=len(reports),newRunsThisInvocation=new_runs,
        optimizerStepsThisInvocation=new_steps,totalOptimizerSteps=360,selectedMethod=selected,representativeSeed=SEEDS[0],
        testOpened=False,webModelReplaced=False,formalTrainingEligible=False)


def representative_epoch(reports,method):
    return next(r['bestEpoch'] for r in reports if r['method']==method and r['seed']==SEEDS[0])
