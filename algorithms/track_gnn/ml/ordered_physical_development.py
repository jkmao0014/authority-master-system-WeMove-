"""P54-X: ordered-visit/three-round encoder, fixed four-run development comparison."""
import copy
import io
import math
import platform
from datetime import datetime, timezone
import torch
import unified_physical_graph as base
import observed_validation_graph as graph
import observed_validation_development as prior
import physical_spatial_diagnosis as spatial
from horizon120_pair_development import OrderedVisitGNN

ROOT=base.ROOT
VERSION='physical120-ordered-development-p54x-v1'
QA='output/physical-spatial-diagnosis-qa/p54w-v1/2026-10-23T16-45-18-574Z'
DIAG='ml/diagnostics/physical120-spatial/p54w-v1/90af0c56432d0c36'
# The old preservation checker excludes this family, not arbitrary new experiment roots.
PARENT=ROOT/'ml/experiments/observed-validation-development/p54x-v1'
NEW_METHODS=('ordered-gnn','ordered-gnn-pair')
METHODS=prior.METHODS+NEW_METHODS
SEEDS=prior.SEEDS
SPEC=dict(epochs=60,batchSize=120,optimizer='Adam',learningRate=.001,weightDecay=0.,hidden=24,
    seeds=list(SEEDS),representativeSeed=20261024,newMethods=list(NEW_METHODS),baselineMethods=list(prior.METHODS),
    maximumNewRuns=4,maximumNewOptimizerSteps=240,baselineRunsReused=6,messageRounds=3,
    encoder='frozen P54E OrderedVisitGNN:3 residual edge-message rounds + entity/visit mean pools + ordered-visit GRU',
    sequenceOrder='sort visit nodes by frozen standardized sequenceIndex, not tensor row order',
    architectureAttribution='combined encoder bundle, not isolated proof of GRU or depth alone',
    loss=prior.SPEC['loss'],pairWeight=.1,pairLoss=prior.SPEC['pairLoss'],
    epochSelection=prior.SPEC['epochSelection'],architectureSelection=prior.SPEC['architectureSelection'],
    classificationThreshold=.5,ranking=prior.SPEC['ranking'],threads=1,device='cpu',deterministic=True,
    normalizationRefit=False,featureChanges=False,hyperparameterSearch=False,
    computeWarning='equal full-batch update counts, not equal parameter count, FLOPs or runtime',
    diagnosticGates=dict(directionalVsShallow='strictly higher mean pair concordance and lower regret; balanced accuracy not lower',
        advantageVsSimple='pair concordance >0.5; regret below MLP/constant; balanced accuracy >=constant; time MAE below MLP',
        statisticalSuperiorityClaim=False,automaticWebPromotion=False),
    validationReuse='same36 development validation used in V/W; not independent final testing',
    physicalRuns=0,testOpeningAuthorized=False,webReplacementAuthorized=False,formalTrainingEligible=False)
CODE=['ml/ordered_physical_development.py','ml/train_ordered_physical_development.py','scripts/run-ordered-physical-development.mjs',
    'ml/horizon120_pair_development.py','ml/observed_validation_development.py']


def run_ids():return [f'{method}-{seed}' for seed in SEEDS for method in NEW_METHODS]


def load_data():
    prior.configure();_,_,data=spatial.load_plan(DIAG)
    qa=ROOT/QA;proof=base.read(qa/'verification-report.json')
    for f,h in base.read(qa/'output-manifest.json')['files'].items():
        if base.file_sha(qa/f)!=h:raise ValueError('P54X W QA file drift')
    if not proof['allEngineeringChecksPassed'] or proof['freshChecks']!=503 or not proof['readyForVersionedOrderedEncoderComparison'] or proof['testOpened']:
        raise ValueError('P54X W readiness')
    for f,h in proof['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54X W code drift')
    proposal=base.read(qa/'next-encoder-comparison-proposal.json')
    if proposal['trainingAuthorized'] is not False or proposal['maximumProposedNewRuns']!=4:
        raise ValueError('P54X original proposal must remain unchanged and unapproved')
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),device='cpu')
    if runtime!=base.read(ROOT/spatial.EXPERIMENT/'protocol.json')['runtime']:raise ValueError('P54X frozen CPU runtime')
    return data


def input_hashes():
    files=[ROOT/QA/'output-manifest.json',ROOT/DIAG/'protocol.json',ROOT/DIAG/'result-manifest.json']
    files += [ROOT/QA/f for f in base.read(ROOT/QA/'output-manifest.json')['files']]
    files += [ROOT/DIAG/f for f in base.read(ROOT/DIAG/'result-manifest.json')['files']]
    return {**prior.input_hashes(),**spatial.input_hashes(),**{f.relative_to(ROOT).as_posix():base.file_sha(f) for f in files}}


def baseline_bindings():
    result=[]
    for seed in SEEDS:
        for method in prior.METHODS:
            rd=ROOT/spatial.EXPERIMENT/'runs'/f'{method}-{seed}'
            result.append(dict(method=method,seed=seed,runDirectory=rd.relative_to(ROOT).as_posix(),
                runManifestSHA256=base.file_sha(rd/'run-manifest.json'),checkpointSHA256=base.file_sha(rd/'selected.pt')))
    return result


def prepare():
    data=load_data()
    protocol=dict(version=VERSION,specification=SPEC,runOrder=run_ids(),inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},baselineBindings=baseline_bindings(),
        runtime=base.read(ROOT/spatial.EXPERIMENT/'protocol.json')['runtime'],
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES},
        authorization=dict(source='user 继续 after P54W ordered encoder comparison next step',maximumNewRuns=4,maximumNewOptimizerSteps=240,
            trainRole='train-new',validationRole='evaluation-only-never-optimizer',rawSourceFlagsRewritten=False,testOpeningAuthorized=False),
        transparency='post-diagnostic development experiment; VAL observations already known; frozen before new encoder fitting',
        formalTrainingEligible=False)
    h=base.sha(protocol);directory=PARENT/h[:16]
    prior.immutable(directory/'protocol.json',protocol);prior.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    prior.immutable(directory/'development-admission.json',dict(protocolSHA256=h,authorizedNewRunIds=run_ids(),
        optimizationCandidateIds=protocol['splitCandidateIds']['train-new'],evaluationOnlyCandidateIds=protocol['splitCandidateIds']['validation-new'],
        maximumNewRuns=4,maximumOptimizerSteps=240,oldDiagnosticFlagsUnchanged=True,testOpeningAuthorized=False,formalTrainingEligible=False))
    if not (directory/'freeze-record.json').exists():
        if (directory/'runs').exists():raise ValueError('P54X late freeze')
        prior.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeAnyNewTrainingRun=True,
            frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,newRuns=4,reusedBaselines=6,maximumOptimizerSteps=240)


def load_plan(directory):
    directory=(ROOT/directory).resolve()
    if directory.parent!=PARENT.resolve():raise ValueError('P54X experiment scope')
    p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids() or directory.name!=h[:16] or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h:
        raise ValueError('P54X protocol mismatch')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE} or p['baselineBindings']!=baseline_bindings():
        raise ValueError('P54X code/input/baseline drift')
    a=base.read(directory/'development-admission.json');f=base.read(directory/'freeze-record.json');data=load_data()
    ids={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES}
    if (p['splitCandidateIds']!=ids or a['protocolSHA256']!=h or a['authorizedNewRunIds']!=run_ids() or a['maximumOptimizerSteps']!=240
            or a['maximumNewRuns']!=4 or a['optimizationCandidateIds']!=ids['train-new'] or a['evaluationOnlyCandidateIds']!=ids['validation-new']
            or a['testOpeningAuthorized'] or f['protocolSHA256']!=h or not f['beforeAnyNewTrainingRun']):
        raise ValueError('P54X frozen admission/split')
    return directory,h,data


def validate_sequence_batch(batch):
    if (not batch['reservedRole'] or len(set(batch['reservedRole']))!=1 or batch['reservedRole'][0] not in graph.ROLES
            or batch['x'].shape[1]!=29 or batch['edgeAttr'].shape[1]!=17 or batch['globalAttr'].shape[1]!=136):
        raise ValueError('P54X ordered batch role/features')
    for n in range(len(batch['candidateId'])):
        visits=(batch['graphIndex']==n)&(batch['xRawKind'][:,1]==1)
        seq=batch['x'][visits,21]
        if len(seq)==0 or len(seq)>32 or not torch.isfinite(seq).all() or len(torch.unique(seq))!=len(seq):
            raise ValueError('P54X ordered visits missing/duplicated/invalid')


class OrderedPhysicalGNN(OrderedVisitGNN):
    """Same frozen encoder equations; additional role/visit-identity validation only."""
    def forward(self,batch):
        validate_sequence_batch(batch)
        return super().forward(batch)


def build_model(method,registry):
    if method in NEW_METHODS:return OrderedPhysicalGNN(registry,SPEC['hidden']).cpu()
    if method in prior.METHODS:return prior.build_model(method,registry)
    raise ValueError('P54X unregistered model')


def train_one(data,method,seed):
    if method not in NEW_METHODS or seed not in SEEDS:raise ValueError('P54X unregistered training run')
    prior.configure();torch.manual_seed(seed);batch=graph.collate(data['train-new'].graphs);validate_sequence_batch(batch)
    if len(batch['candidateId'])!=120 or set(batch['reservedRole'])!={'train-new'}:raise ValueError('P54X optimizer must only consume TRAIN120')
    model=build_model(method,data['train-new'].registry);initial=prior.metrics.state_hash(model.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);best=None;score=float('inf');history=[];best_epoch=None
    for epoch in range(1,61):
        model.train();optimizer.zero_grad(set_to_none=True);out=model(batch);task,_=graph.multitask_loss(out,batch)
        pair,count=graph.paired_time_loss(out,batch,data['pairs']['train-new']);loss=task+(.1*pair if method=='ordered-gnn-pair' else 0)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('P54X nonfinite loss/gradients')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('P54X nonfinite weights')
        rows=prior.predictions(model,data['validation-new']);criterion=prior.metrics.selection_criterion(rows,data['validation-new'].graphs)
        history.append(dict(epoch=epoch,trainingLoss=float(loss.detach()),trainingTaskLoss=float(task.detach()),trainingPairLoss=float(pair.detach()),
            usefulTrainPairs=count,validationCriterion=criterion))
        if criterion['value']<score:score=criterion['value'];best=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(best)
    if prior.metrics.state_hash(best)==initial:raise ValueError('P54X no weight update')
    tr,vr=[prior.predictions(model,data[r]) for r in graph.ROLES]
    report=dict(method=method,seed=seed,bestEpoch=best_epoch,epochs=60,optimizerSteps=60,optimizationGraphs=120,validationGradientSteps=0,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=prior.metrics.state_hash(best),parameterCount=sum(p.numel() for p in model.parameters()),
        weightsChanged=True,gradientsFinite=True,pairedLossEnabled=method=='ordered-gnn-pair',
        train=prior.evaluate(tr,data['train-new'],{tuple(sorted(p['candidateIds'])) for p in data['pairs']['train-new']}),
        validation=prior.evaluate(vr,data['validation-new'],data['proofs']),testOpened=False,formalTrainingEligible=False)
    return best,report,history,tr,vr


def verify_run(directory,h,data,method,seed):
    manifest=base.read(directory/'run-manifest.json')
    if manifest['protocolSHA256']!=h or manifest['method']!=method or manifest['seed']!=seed:raise ValueError('P54X run identity')
    expected={'claim.json','selected.pt','report.json','learning-curves.json','train-predictions.jsonl','validation-predictions.jsonl'}
    if set(manifest['files'])!=expected:raise ValueError('P54X run file coverage')
    for f,v in manifest['files'].items():
        if base.file_sha(directory/f)!=v:raise ValueError('P54X run artifact drift')
    checkpoint=torch.load(directory/'selected.pt',map_location='cpu',weights_only=True)
    report=base.read(directory/'report.json');history=base.read(directory/'learning-curves.json')
    if (checkpoint['protocolSHA256']!=h or checkpoint['method']!=method or checkpoint['seed']!=seed or report['method']!=method or report['seed']!=seed
            or checkpoint['epoch']!=report['bestEpoch'] or prior.metrics.state_hash(checkpoint['stateDict'])!=report['selectedTensorStateSHA256']):raise ValueError('P54X checkpoint binding')
    earliest=min(history,key=lambda r:(r['validationCriterion']['value'],r['epoch']))
    if (len(history)!=60 or [r['epoch'] for r in history]!=list(range(1,61)) or earliest['epoch']!=report['bestEpoch']
            or report['optimizerSteps']!=60 or report['validationGradientSteps']!=0 or not report['gradientsFinite']):raise ValueError('P54X budget/selection')
    model=build_model(method,data['train-new'].registry);model.load_state_dict(checkpoint['stateDict'])
    for role,name in [('train-new','train'),('validation-new','validation')]:
        rows=prior.predictions(model,data[role]);proofs={tuple(sorted(p['candidateIds'])) for p in data['pairs'][role]}
        if b''.join(base.encode(r) for r in rows)!=(directory/(name+'-predictions.jsonl')).read_bytes():raise ValueError('P54X prediction reproducibility')
        if prior.evaluate(rows,data[role],proofs)!=report[name]:raise ValueError('P54X metric reproducibility')
    return report


def load_baselines(data):
    reports=[]
    for b in baseline_bindings():
        reports.append(prior.verify_run(ROOT/b['runDirectory'],base.file_sha(ROOT/spatial.EXPERIMENT/'protocol.json'),data,b['method'],b['seed']))
    return reports


def aggregate(reports,data):
    def stats(values):
        average=sum(values)/len(values)
        return dict(values=values,mean=average,populationStd=math.sqrt(sum((v-average)**2 for v in values)/len(values)))
    extract={'criterion':lambda r:r['selectionCriterion']['value'],'accuracy':lambda r:r['capture']['Accuracy'],
        'balancedAccuracy':lambda r:r['capture']['BalancedAccuracy'],'ROC_AUC':lambda r:r['capture']['ROCAUC'],
        'successfulTimeMAE':lambda r:r[graph.REGRESSIONS[0]]['MAE'],'pairConcordance':lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda r:r['routeSelection']['top1CaptureRate'],'top3AnyCaptureRate':lambda r:r['routeSelection']['top3AnyCaptureRate'],
        'meanRegretSeconds':lambda r:r['routeSelection']['meanRegretSeconds']}
    comp={m:{key:stats([fn(r['validation']) for r in reports if r['method']==m]) for key,fn in extract.items()} for m in METHODS}
    selected=min(METHODS,key=lambda m:(comp[m]['criterion']['mean'],METHODS.index(m)))
    constants=prior.evaluate(prior.constant_baseline(data),data['validation-new'],data['proofs'])
    get=lambda m,key:comp[m][key]['mean']
    gates={m:dict(directionalVsShallow=get(m,'pairConcordance')>get('edge-gnn','pairConcordance') and get(m,'meanRegretSeconds')<get('edge-gnn','meanRegretSeconds') and get(m,'balancedAccuracy')>=get('edge-gnn','balancedAccuracy'),
        advantageVsSimple=get(m,'pairConcordance')>.5 and get(m,'meanRegretSeconds')<min(get('global-mlp','meanRegretSeconds'),constants['routeSelection']['meanRegretSeconds'])
            and get(m,'balancedAccuracy')>=constants['capture']['BalancedAccuracy'] and get(m,'successfulTimeMAE')<get('global-mlp','successfulTimeMAE')) for m in NEW_METHODS}
    deltas=[]
    for a,b,name in [('ordered-gnn','edge-gnn','encoder-without-pair'),('ordered-gnn-pair','edge-gnn-pair','encoder-with-pair'),
            ('edge-gnn-pair','edge-gnn','pair-with-shallow'),('ordered-gnn-pair','ordered-gnn','pair-with-ordered')]:
        deltas.append(dict(contrast=name,newMethod=a,reference=b,meanDifferences={k:get(a,k)-get(b,k) for k in extract}))
    return dict(version=VERSION,comparisons=comp,validationSelectedMethod=selected,representativeSeed=SEEDS[0],
        representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]},diagnosticGates=gates,controlledContrasts=deltas,
        constantBaseline=constants,newTrainingRuns=4,newOptimizerSteps=240,reusedBaselineRuns=6,
        parameterCounts={m:sum(p.numel() for p in build_model(m,data['train-new'].registry).parameters()) for m in METHODS},
        statisticalSuperiorityEstablished=False,webPromotionAuthorized=False,
        limitations=['VAL36 has already been reused for development; not independent final evaluation',
            'only8 captured VAL routes and6 useful pairs in2 correlated components;2 seeds are not significance evidence',
            'combined encoder changes depth, sequence aggregation and parameter count; not isolated GRU attribution',
            'same60 full-batch updates per model, not equal FLOPs or runtime',
            'finite pre-generated candidate pools, not online beam search or global-optimality proof'],
        testOpened=False,formalTrainingEligible=False)


def train(directory,verify_only=False):
    directory,h,data=load_plan(directory);reports=load_baselines(data);new_steps=0;new_runs=0
    for seed in SEEDS:
        for method in NEW_METHODS:
            rd=directory/'runs'/f'{method}-{seed}'
            if (rd/'run-manifest.json').exists():reports.append(verify_run(rd,h,data,method,seed));continue
            if verify_only:raise ValueError('P54X incomplete run; verification cannot optimize')
            if (rd/'claim.json').exists():raise ValueError('P54X interrupted claim needs review; no automatic repeat')
            prior.immutable(rd/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=60,startedAtUtc=datetime.now(timezone.utc).isoformat()))
            print(f'P54X {method} seed={seed} fixed60 full-batch updates',flush=True,file=__import__('sys').stderr)
            state,report,history,tr,vr=train_one(data,method,seed)
            buffer=io.BytesIO();torch.save(dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,epoch=report['bestEpoch'],
                stateDict=state,developmentOnly=True,formalTrainingEligible=False),buffer)
            files={'selected.pt':buffer.getvalue(),'report.json':base.encode(report),'learning-curves.json':base.encode(history),
                'train-predictions.jsonl':b''.join(base.encode(p) for p in tr),'validation-predictions.jsonl':b''.join(base.encode(p) for p in vr)}
            for f,b in files.items():prior.immutable(rd/f,b)
            prior.immutable(rd/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,files={f:base.file_sha(rd/f) for f in list(files)+['claim.json']}))
            reports.append(verify_run(rd,h,data,method,seed));new_steps+=60;new_runs+=1
    result=aggregate(reports,data);method=result['validationSelectedMethod'];seed=SEEDS[0]
    checkpoint=(directory if method in NEW_METHODS else ROOT/spatial.EXPERIMENT)/'runs'/f'{method}-{seed}'/'selected.pt'
    representative=next(r for r in reports if r['method']==method and r['seed']==seed)
    frozen=dict(version=VERSION,protocolSHA256=h,method=method,representativeSeed=seed,epoch=representative['bestEpoch'],
        checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpointSHA256=base.file_sha(checkpoint),graphContextHash=prior.GRAPH_HASH,
        classificationThreshold=.5,developmentOnly=True,webReplacement=False,testOpened=False,formalTrainingEligible=False)
    files={'comparison-report.json':base.encode(result),'frozen-selection.json':base.encode(frozen),'baseline-bindings.json':base.encode(baseline_bindings())}
    for f,b in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54X missing aggregate')
        prior.immutable(directory/f,b)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files},newRuns={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54X missing result manifest')
    prior.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedNewRuns=4,reusedBaselineRuns=6,
        newRunsThisInvocation=new_runs,optimizerStepsThisInvocation=new_steps,totalNewOptimizerSteps=240,
        selectedMethod=method,representativeSeed=seed,testOpened=False,webModelReplaced=False,formalTrainingEligible=False)
