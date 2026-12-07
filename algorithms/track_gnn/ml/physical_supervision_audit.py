"""P54-Y TRAIN-only coverage and autograd diagnostics; never optimize or parse VAL graphs."""
import hashlib
import math
import platform
import re
from collections import Counter,defaultdict
from contextlib import contextmanager
from datetime import datetime,timezone
from unittest.mock import patch
import torch
import torch.nn.functional as F
import unified_physical_graph as base
import observed_validation_graph as graph
from observed_validation_dataset import ObservedValidationDataset,load_artifacts
from convert_observed_validation import validate_pairs
import ordered_physical_development as prior
import physical_spatial_diagnosis as spatial

ROOT=base.ROOT
VERSION='physical120-supervision-gradient-audit-p54y-v1'
EXPERIMENT='ml/experiments/observed-validation-development/p54x-v1/44d5a06903d3d480'
QA='output/ordered-physical-development-qa/p54x-v1/2026-10-23T17-14-23-464Z'
PARENT=ROOT/'ml/diagnostics/physical120-supervision/p54y-v1'
CODE=['ml/physical_supervision_audit.py','ml/run_physical_supervision_audit.py','scripts/run-physical-supervision-audit.mjs']
SPEC=dict(roles=['train-new'],trainingGraphs=120,models=10,states=['initial','selected'],snapshots=20,
    pairWeight=.1,minimumPairGapSeconds=.5,gradientZeroTolerance=1e-12,mlpNumericalZeroTolerance=1e-6,
    gradientSpace='raw Euclidean parameter gradients; not Adam-preconditioned updates or causal attribution',
    trunkDefinition='all trainable parameters except top-level regression/capture/failure heads',
    initialReconstruction='original fixed seed and frozen model code; verify original initial tensor hash',
    supervisionSource='TRAIN120 labels and74 TRAIN pairs only; VAL graph bytes may be hashed but never parsed',
    checkpointSource='all10 frozen V/X runs, no new checkpoint/seed selection',
    resultUse='diagnosis only; no weight sweep, hyperparameter selection, new labels, or training',
    optimizerSteps=0,newPhysicalRuns=0,validationGradientSnapshots=0,testOpeningAuthorized=False,webModelReplacement=False,formalTrainingEligible=False)


@contextmanager
def audit_guard():
    with spatial.optimizer_guard(),patch.object(torch.Tensor,'backward',side_effect=RuntimeError('P54Y Tensor.backward forbidden; use non-accumulating autograd.grad')):
        yield


def pin(directory,name):
    directory=(ROOT/directory).resolve();manifest=base.read(directory/name)
    for f,h in manifest['files'].items():
        path=(directory/f).resolve()
        if path.parent!=directory or base.file_sha(path)!=h:raise ValueError('P54Y prerequisite file/hash scope')
    return manifest


def sha_metadata(path,key):
    # Only decode the named scalar metadata, not stored validation metrics or labels.
    matches=re.findall(rb'"'+key.encode('ascii')+rb'"\s*:\s*"([0-9a-f]{64})"',path.read_bytes())
    if len(matches)!=1:raise ValueError('P54Y missing/ambiguous model hash metadata')
    return matches[0].decode('ascii')


def train_curve_metadata(path):
    content=path.read_bytes();result={}
    for key in ('trainingTaskLoss','trainingPairLoss','trainingLoss'):
        matches=re.findall(rb'"'+key.encode('ascii')+rb'"\s*:\s*([-+0-9.eE]+)',content)
        if len(matches)!=60:raise ValueError('P54Y TRAIN curve missing60 entries')
        result[key]=[float(x) for x in matches]
    base.finite(result);return result


def bindings():
    p=base.read(ROOT/EXPERIMENT/'protocol.json')
    result=[dict(method=b['method'],seed=b['seed'],runDirectory=b['runDirectory'],runManifestSHA256=b['runManifestSHA256']) for b in p['baselineBindings']]
    manifest=base.read(ROOT/EXPERIMENT/'result-manifest.json')
    for seed in prior.SEEDS:
        for method in prior.NEW_METHODS:
            rid=f'{method}-{seed}';rd=EXPERIMENT+'/runs/'+rid
            result.append(dict(method=method,seed=seed,runDirectory=rd,runManifestSHA256=manifest['newRuns'][rid]))
    if len(result)!=10 or len({(r['method'],r['seed']) for r in result})!=10:raise ValueError('P54Y exact10 models')
    return result


def load_train():
    prior.prior.configure();qa=pin(QA,'output-manifest.json');q=base.read(ROOT/QA/'verification-report.json')
    if not q['allEngineeringChecksPassed'] or q['freshChecks']!=585 or q['testOpened']:raise ValueError('P54Y X readiness')
    for f,h in q['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54Y X implementation drift')
    p=base.read(ROOT/EXPERIMENT/'protocol.json');h=base.file_sha(ROOT/EXPERIMENT/'protocol.json')
    if h!=base.read(ROOT/EXPERIMENT/'protocol-manifest.json')['protocolSHA256'] or p['version']!=prior.VERSION:
        raise ValueError('P54Y X protocol hash')
    for f,v in {**p['codeHashes'],**p['inputHashes']}.items():
        if base.file_sha(ROOT/f)!=v:raise ValueError('P54Y frozen X dependency drift')
    pin(EXPERIMENT,'result-manifest.json')
    for b in bindings():
        rd=ROOT/b['runDirectory'];m=pin(b['runDirectory'],'run-manifest.json')
        if base.file_sha(rd/'run-manifest.json')!=b['runManifestSHA256'] or m['method']!=b['method'] or m['seed']!=b['seed']:
            raise ValueError('P54Y frozen model identity')
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),device='cpu')
    if runtime!=p['runtime']:raise ValueError('P54Y frozen CPU runtime')
    # This loader hashes the VAL file via its manifest, but never constructs a VAL Dataset or parses its graph labels.
    directory,context,registry,schema,params=load_artifacts(prior.prior.GRAPH)
    data=ObservedValidationDataset(directory,'train-new')
    if len(data)!=120 or [g['candidateId'] for g in data]!=p['splitCandidateIds']['train-new'] or params['candidateIds']!=p['splitCandidateIds']['train-new']:
        raise ValueError('P54Y original TRAIN120 identity')
    if set(context['splitCandidateIds']['validation-new'])&set(params['candidateIds']):raise ValueError('P54Y role leakage')
    pairs=base.read(directory/'train-pairs.json');validate_pairs(pairs,data.graphs,'train-new')
    return data,pairs


def input_hashes():
    files=[ROOT/EXPERIMENT/'protocol.json',ROOT/EXPERIMENT/'protocol-manifest.json',ROOT/EXPERIMENT/'result-manifest.json',
        ROOT/QA/'output-manifest.json',ROOT/QA/'verification-report.json',prior.prior.GRAPH/'data-manifest.json']
    for f in ('context.json','train-new.jsonl','train-pairs.json','vocabulary.json','train-normalization.json','feature-schema.json','component-audit.json'):
        files.append(prior.prior.GRAPH/f)
    for b in bindings():
        rd=ROOT/b['runDirectory'];files+=[rd/'run-manifest.json',rd/'selected.pt',rd/'report.json',rd/'learning-curves.json']
    return {f.relative_to(ROOT).as_posix():base.file_sha(f) for f in files}


def prepare():
    data,pairs=load_train()
    p=dict(version=VERSION,specification=SPEC,modelBindings=bindings(),inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},trainingCandidateIds=[g['candidateId'] for g in data],
        runtime=base.read(ROOT/EXPERIMENT/'protocol.json')['runtime'],trainingAuthorized=False,testOpened=False,formalTrainingEligible=False)
    h=base.sha(p);directory=PARENT/h[:16]
    prior.prior.immutable(directory/'protocol.json',p);prior.prior.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    if not (directory/'freeze-record.json').exists():
        if (directory/'result-manifest.json').exists():raise ValueError('P54Y late freeze')
        prior.prior.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeGradientAudit=True,frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,trainingGraphs=120,models=10,snapshots=20)


def load_plan(directory):
    directory=(ROOT/directory).resolve()
    if directory.parent!=PARENT.resolve():raise ValueError('P54Y directory scope')
    p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (directory.name!=h[:16] or p['version']!=VERSION or p['specification']!=SPEC
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54Y protocol mismatch')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE} or p['modelBindings']!=bindings():
        raise ValueError('P54Y input/model/code drift')
    f=base.read(directory/'freeze-record.json')
    if f['protocolSHA256']!=h or not f['beforeGradientAudit']:raise ValueError('P54Y missing freeze')
    data,pairs=load_train()
    if p['trainingCandidateIds']!=[g['candidateId'] for g in data]:raise ValueError('P54Y TRAIN ID drift')
    return directory,h,data,pairs


def classify_pair(pair,by_id):
    a,b=[by_id[c] for c in pair['candidateIds']]
    if a['reservedRole']!='train-new' or b['reservedRole']!='train-new':raise ValueError('P54Y non-TRAIN pair')
    ca,cb=[g['labels']['classificationRaw'][0] for g in (a,b)]
    if pair['rankingLabelMask']:return 'useful-both-captured-gap'
    if ca!=cb:return 'capture-contrast-not-success-time-pair'
    return 'both-captured-below-gap' if ca else 'both-failed-no-success-time'


def coverage(data,pairs):
    by_id={g['candidateId']:g for g in data};pair_rows=[]
    for p in pairs:
        a,b=[by_id[c] for c in p['candidateIds']]
        pair_rows.append(dict(pairId=p['pairId'],candidateIds=p['candidateIds'],componentId=p['componentId'],poolId=p['poolId'],
            mechanism=a['mechanism'],reason=classify_pair(p,by_id),rankingLabelMask=p['rankingLabelMask'],
            firstMinusSecondSuccessfulTime=p['firstMinusSecondSuccessfulTime'],globalInputsEqual=a['globalRaw']==b['globalRaw'],formalTrainingEligible=False))
    useful=[p for p in pair_rows if p['rankingLabelMask']];eligible_ids={c for p in useful for c in p['candidateIds']}
    components=[]
    for component in sorted({g['componentId'] for g in data}):
        gs=[g for g in data if g['componentId']==component];ps=[p for p in pair_rows if p['componentId']==component]
        components.append(dict(componentId=component,routes=len(gs),captured=sum(g['labels']['classificationRaw'][0] for g in gs),
            staticPairs=len(ps),usefulPairs=sum(p['rankingLabelMask'] for p in ps),pairReasons=dict(Counter(p['reason'] for p in ps))))
    mechanisms={}
    for m in sorted({g['mechanism'] for g in data}):
        gs=[g for g in data if g['mechanism']==m];ps=[p for p in pair_rows if p['mechanism']==m]
        mechanisms[m]=dict(routes=len(gs),captured=sum(g['labels']['classificationRaw'][0] for g in gs),
            usefulPairs=sum(p['rankingLabelMask'] for p in ps),uniqueUsefulCandidates=len({c for p in ps if p['rankingLabelMask'] for c in p['candidateIds']}),
            usefulComponents=len({p['componentId'] for p in ps if p['rankingLabelMask']}),pairReasons=dict(Counter(p['reason'] for p in ps)))
    result=dict(trainingGraphs=120,captured=sum(g['labels']['classificationRaw'][0] for g in data),physicalFailures=sum(not g['labels']['classificationRaw'][0] for g in data),
        staticPairs=len(pair_rows),usefulPairs=len(useful),pairReasons=dict(Counter(p['reason'] for p in pair_rows)),
        uniqueUsefulCandidates=len(eligible_ids),successCandidatesWithoutUsefulPair=sum(g['labels']['classificationRaw'][0] and g['candidateId'] not in eligible_ids for g in data),
        totalComponents=len(components),usefulComponents=sum(c['usefulPairs']>0 for c in components),
        usefulPools=len({p['poolId'] for p in useful}),perMechanism=mechanisms,components=components,
        validationGraphLabelsParsed=0,rawFlagsUnchanged=True,formalTrainingEligible=False)
    base.finite(result);return result,pair_rows


def loss_terms(out,batch,pairs):
    if set(batch['reservedRole'])!={'train-new'}:raise ValueError('P54Y gradients require TRAIN only')
    terms={}
    for i,name in enumerate(graph.REGRESSIONS):
        mask=batch['regressionLossMask'][:,i]
        terms[name]=F.mse_loss(out['regression'][mask,i],batch['regression'][mask,i]) if mask.any() else out['regression'][:,i].sum()*0
    mask=batch['classificationLossMask'][:,0]
    terms['capture']=F.binary_cross_entropy_with_logits(out['capture'][mask],batch['classification'][mask,0].float())
    mask=batch['classificationLossMask'][:,1]
    terms['failureWeighted']=.1*F.cross_entropy(out['failure'][mask],batch['classification'][mask,1])
    task,_=graph.multitask_loss(out,batch);terms['task']=task
    terms['pair'],count=graph.paired_time_loss(out,batch,pairs)
    if not torch.allclose(sum(terms[k] for k in list(graph.REGRESSIONS)+['capture','failureWeighted']),task,atol=1e-7,rtol=1e-6):
        raise ValueError('P54Y loss decomposition mismatch')
    return terms,count


def vector_grad(loss,params):
    grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().reshape(-1).double() for p,g in zip(params,grad,strict=True)])


def relation(a,b):
    na,nb=float(torch.linalg.vector_norm(a)),float(torch.linalg.vector_norm(b))
    return dict(firstNorm=na,secondNorm=nb,normRatio=na/nb if nb>1e-12 else None,
        cosine=float(torch.dot(a,b)/(na*nb)) if na>1e-12 and nb>1e-12 else None)


def pair_output_formula(out,batch,pairs):
    ids={c:i for i,c in enumerate(batch['candidateId'])};eligible=[p for p in pairs if p['rankingLabelMask']]
    expected=torch.zeros_like(out['regression']);n=len(eligible)
    for p in eligible:
        a,b=[ids[c] for c in p['candidateIds']];sign=p['rankingTarget']
        value=-sign*torch.sigmoid(-sign*(out['regression'][a,0]-out['regression'][b,0]))/n
        expected[a,0]+=value;expected[b,0]-=value
    return expected


def snapshot_gradient(model,batch,pairs,method,seed,state):
    model.eval();before=spatial.batch_hash(model.state_dict());batch_before=spatial.batch_hash(batch)
    named=list(model.named_parameters());params=tuple(p for _,p in named)
    out=model(batch);terms,count=loss_terms(out,batch,pairs)
    vectors={name:vector_grad(loss,params) for name,loss in terms.items()};weighted=.1*vectors['pair']
    formula=pair_output_formula(out,batch,pairs)
    actual=torch.autograd.grad(terms['pair'],out['regression'],retain_graph=True)[0]
    if not torch.allclose(actual,formula,atol=1e-7,rtol=1e-6):raise ValueError('P54Y pair output derivative formula mismatch')
    if not torch.allclose(sum(vectors[k] for k in list(graph.REGRESSIONS)+['capture','failureWeighted']),vectors['task'],atol=1e-6,rtol=1e-5):
        raise ValueError('P54Y parameter gradient sum mismatch')
    masks=[]
    for name,p in named:masks.extend([not name.startswith(('regression.','capture.','failure.'))]*p.numel())
    trunk=torch.tensor(masks,dtype=torch.bool)
    comparisons={'weightedPairVsTask':relation(weighted,vectors['task']),
        'weightedPairVsSuccessTime':relation(weighted,vectors[graph.REGRESSIONS[0]]),
        'trunkWeightedPairVsTask':relation(weighted[trunk],vectors['task'][trunk]),
        'trunkWeightedPairVsSuccessTime':relation(weighted[trunk],vectors[graph.REGRESSIONS[0]][trunk])}
    if any(not torch.isfinite(v).all() for v in vectors.values()):raise ValueError('P54Y nonfinite gradients')
    if before!=spatial.batch_hash(model.state_dict()) or batch_before!=spatial.batch_hash(batch) or any(p.grad is not None for p in params):
        raise ValueError('P54Y state/gradient accumulation mutation')
    result=dict(method=method,seed=seed,state=state,trainingGraphs=120,usefulPairs=count,
        losses={k:float(v.detach()) for k,v in terms.items()},parameterGradientNorms={k:float(torch.linalg.vector_norm(v)) for k,v in vectors.items()},
        actualOriginalPairCoefficient=.1 if method.endswith('-pair') else 0.,auditPairCoefficient=.1,
        weightedPairLoss=float((.1*terms['pair']).detach()),comparisons=comparisons,
        pairOutputDerivativeFormulaPassed=True,gradientSumPassed=True,allGradientsFinite=True,weightsAndInputsUnchanged=True,
        parameterGradientsUnpopulated=True,optimizerSteps=0,formalTrainingEligible=False)
    base.finite(result);return result


def run(directory,verify_only=False):
    directory,h,data,pairs=load_plan(directory);cov,pair_rows=coverage(data,pairs);batch=graph.collate(data.graphs);results=[];curves=[]
    with audit_guard():
        for b in bindings():
            method,seed=b['method'],b['seed'];rd=ROOT/b['runDirectory'];ck=torch.load(rd/'selected.pt',map_location='cpu',weights_only=True)
            if ck['method']!=method or ck['seed']!=seed:raise ValueError('P54Y checkpoint method/seed')
            torch.manual_seed(seed);model=prior.build_model(method,data.registry)
            if spatial.batch_hash(model.state_dict())!=sha_metadata(rd/'report.json','initialTensorStateSHA256'):
                raise ValueError('P54Y initial model reconstruction mismatch')
            print(f'P54Y TRAIN-only gradient audit {method} seed={seed}',file=__import__('sys').stderr,flush=True)
            initial=snapshot_gradient(model,batch,pairs,method,seed,'initial');results.append(initial)
            model.load_state_dict(ck['stateDict'])
            if spatial.batch_hash(model.state_dict())!=sha_metadata(rd/'report.json','selectedTensorStateSHA256'):
                raise ValueError('P54Y selected model hash mismatch')
            selected=snapshot_gradient(model,batch,pairs,method,seed,'selected');results.append(selected)
            curve=train_curve_metadata(rd/'learning-curves.json');coefficient=.1 if method.endswith('-pair') else 0.
            if not all(abs(loss-task-coefficient*pair)<2e-6 for loss,task,pair in zip(curve['trainingLoss'],curve['trainingTaskLoss'],curve['trainingPairLoss'],strict=True)):
                raise ValueError('P54Y original pair integration mismatch')
            if abs(curve['trainingPairLoss'][0]-initial['losses']['pair'])>2e-6:raise ValueError('P54Y initial pair loss does not match original TRAIN curve')
            curves.append(dict(method=method,seed=seed,epochs=60,originalCoefficient=coefficient,
                originalIntegrationAll60Passed=True,firstPairLoss=curve['trainingPairLoss'][0],lastPairLoss=curve['trainingPairLoss'][-1],
                selectedPairLoss=selected['losses']['pair'],selectedEpoch=ck['epoch']))
    mlp=[r for r in results if r['method']=='global-mlp']
    if not all(r['parameterGradientNorms']['pair']<=SPEC['mlpNumericalZeroTolerance'] for r in mlp):raise ValueError('P54Y MLP cancellation negative control')
    report=dict(version=VERSION,protocolSHA256=h,trainingGraphs=120,models=10,snapshots=20,lossGradientSnapshots=len(results),
        modelWeightsUnchanged=True,inputsAndRawLabelsUnchanged=True,initialReconstructionVerified=True,
        gradientFormulaAndSumPassed=True,originalPairIntegrationAll60Passed=True,mlpGradientCancellationPassed=True,
        allGradientsFinite=True,validationGraphLabelsParsed=0,validationGradientSnapshots=0,optimizerSteps=0,newPhysicalRuns=0,
        trainingAuthorized=False,testOpened=False,webModelReplaced=False,formalTrainingEligible=False,
        limitations=['initial and validation-selected checkpoints only, not gradients along the60-step optimization trajectory',
            'raw Euclidean gradient magnitudes are not Adam-preconditioned updates and cannot alone prove a cause',
            'non-pair model weighted-pair diagnostics are hypothetical, not a claim those runs used a pair term',
            '27 useful TRAIN pairs overlap candidates/pools/components; not27 independent tasks',
            'no VAL graph labels or new test metrics used to choose pair weights; no sweep or retraining performed'])
    files={'audit-report.json':base.encode(report),'coverage-summary.json':base.encode(cov),'pair-coverage.jsonl':b''.join(base.encode(p) for p in pair_rows),
        'gradient-snapshots.jsonl':b''.join(base.encode(r) for r in results),'original-loss-integration.json':base.encode(curves)}
    for f,b in files.items():
        if verify_only and not (directory/f).exists():raise ValueError('P54Y missing audit output')
        prior.prior.immutable(directory/f,b)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54Y missing manifest')
    prior.prior.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,trainingGraphs=120,models=10,snapshots=20,
        allEngineeringChecksPassed=True,optimizerSteps=0,newPhysicalRuns=0,validationGraphLabelsParsed=0,testOpened=False,formalTrainingEligible=False)
