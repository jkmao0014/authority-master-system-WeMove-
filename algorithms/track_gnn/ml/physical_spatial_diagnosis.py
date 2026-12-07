"""P54-W: frozen-model tensor sensitivity, not physical counterfactuals or new training."""
import json
import hashlib
import math
import platform
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
import torch
import unified_physical_graph as base
import observed_validation_graph as graph
import observed_validation_development as prior

ROOT=base.ROOT
VERSION='physical120-spatial-sensitivity-p54w-v1'
EXPERIMENT='ml/experiments/observed-validation-development/p54v-v1/511877615fe3c95b'
QA='output/observed-validation-development-qa/p54v-v1/2026-10-23T16-21-14-183Z'
PARENT=ROOT/'ml/diagnostics/physical120-spatial/p54w-v1'
NODE_GROUPS={
    'absolute-coordinate-mean':[2,3,4,10,11,12,13,14,15],
    'height-mean':[3,6,11,14,20],
    'orientation-mean':[8,9,16,17,18,19],
    'sequence-position-mean':[21,22]}
EDGE_GEOMETRY=[0,1,2,3,4,5,10,11,12,13,14,15,16]
VARIANTS=['identity','node-permutation','edge-permutation',*NODE_GROUPS,
    'edge-geometry-mean','sequence-edges-removed','membership-edges-removed','all-edges-removed','global-mean']
CODE=['ml/physical_spatial_diagnosis.py','ml/run_physical_spatial_diagnosis.py','scripts/run-physical-spatial-diagnosis.mjs']
SPEC=dict(variants=VARIANTS,nodeGroups=NODE_GROUPS,edgeGeometryColumns=EDGE_GEOMETRY,roles=list(graph.ROLES),
    runIds=prior.run_ids(),device='cpu',threads=1,deterministic=True,controlAtol=2e-6,controlRtol=2e-5,
    pairTieToleranceSeconds=1e-5,optimizationSteps=0,newPhysicalRuns=0,testOpeningAuthorized=False,
    meanImputation='zero in frozen standardized tensors; no normalization fit',
    meaning='synthetic input sensitivity only; interventions may violate geometry and are never physical candidates or labels',
    scorePolicy='no perturbed-input accuracy/MAE leaderboard, no variant selection, no threshold tuning',
    architectureFact='one local message round followed by global entity/visit mean pooling; no explicit whole-visit recurrent encoder',
    causalClaim=False,webModelReplacement=False,formalTrainingEligible=False)


def optimizer_guard():
    from contextlib import ExitStack
    stack=ExitStack()
    for name in ('Adam','AdamW','SGD'):
        stack.enter_context(patch.object(torch.optim,name,side_effect=RuntimeError('P54W optimization forbidden')))
    return stack


def load_prior():
    directory,h,data=prior.load_plan(EXPERIMENT)
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),device='cpu')
    if runtime!=base.read(directory/'protocol.json')['runtime']:raise ValueError('P54W frozen CPU runtime mismatch')
    qa=ROOT/QA;manifest=base.read(qa/'output-manifest.json');report=base.read(qa/'verification-report.json')
    for f,expected in manifest['files'].items():
        if base.file_sha(qa/f)!=expected:raise ValueError('P54W prerequisite QA file')
    if not report['allEngineeringChecksPassed'] or report['freshChecks']!=398 or report['testOpened']:
        raise ValueError('P54W prerequisite QA not accepted')
    for f,expected in report['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=expected:raise ValueError('P54W prerequisite source drift')
    result=base.read(directory/'result-manifest.json')
    if result['protocolSHA256']!=h or set(result['runs'])!=set(prior.run_ids()):raise ValueError('P54W completed6 runs')
    for f,expected in result['files'].items():
        if base.file_sha(directory/f)!=expected:raise ValueError('P54W prior result drift')
    for rid,expected in result['runs'].items():
        rd=directory/'runs'/rid
        if base.file_sha(rd/'run-manifest.json')!=expected:raise ValueError('P54W prior run manifest')
        for f,expected in base.read(rd/'run-manifest.json')['files'].items():
            if base.file_sha(rd/f)!=expected:raise ValueError('P54W prior run artifact')
    return directory,h,data


def input_hashes():
    files=[ROOT/EXPERIMENT/'protocol.json',ROOT/EXPERIMENT/'result-manifest.json',ROOT/QA/'output-manifest.json',
        prior.GRAPH/'data-manifest.json']
    files += [prior.GRAPH/f for f in base.read(prior.GRAPH/'data-manifest.json')['files']]
    for rid in prior.run_ids():
        rd=ROOT/EXPERIMENT/'runs'/rid
        files += [rd/'run-manifest.json']+[rd/f for f in base.read(rd/'run-manifest.json')['files']]
    return {f.relative_to(ROOT).as_posix():base.file_sha(f) for f in files}


def prepare():
    _,h,data=load_prior()
    protocol=dict(version=VERSION,specification=SPEC,priorProtocolSHA256=h,inputHashes=input_hashes(),
        codeHashes={f:base.file_sha(ROOT/f) for f in CODE},runtime=base.read(ROOT/EXPERIMENT/'protocol.json')['runtime'],
        splitCandidateIds={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES},
        transparency='post-development diagnosis of known VAL failures; not independent evaluation or physics evidence',
        trainingAuthorized=False,testOpened=False,formalTrainingEligible=False)
    h=base.sha(protocol);directory=PARENT/h[:16]
    prior.immutable(directory/'protocol.json',protocol)
    prior.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
    if not (directory/'freeze-record.json').exists():
        if (directory/'result-manifest.json').exists():raise ValueError('P54W freeze after result forbidden')
        prior.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeSensitivityRuns=True,
            frozenAtUtc=datetime.now(timezone.utc).isoformat(),formalTrainingEligible=False))
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,variants=len(VARIANTS),models=6)


def load_plan(directory):
    directory=(ROOT/directory).resolve()
    if directory.parent!=PARENT.resolve():raise ValueError('P54W output scope')
    p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (p['version']!=VERSION or p['specification']!=SPEC or directory.name!=h[:16]
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54W protocol drift')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE}:
        raise ValueError('P54W frozen input/code drift')
    freeze=base.read(directory/'freeze-record.json')
    if freeze['protocolSHA256']!=h or not freeze['beforeSensitivityRuns']:raise ValueError('P54W missing prior freeze')
    _,_,data=load_prior()
    if p['splitCandidateIds']!={r:[g['candidateId'] for g in data[r]] for r in graph.ROLES}:raise ValueError('P54W split identity')
    return directory,h,data


def clone_batch(batch):
    return {k:v.clone() if isinstance(v,torch.Tensor) else list(v) if isinstance(v,list) else v for k,v in batch.items()}


def reverse_blocks(ptr):
    return torch.cat([torch.arange(int(a),int(b)).flip(0) for a,b in zip(ptr[:-1],ptr[1:],strict=True)])


def filter_edges(batch,keep):
    result=clone_batch(batch);old_ptr=batch['edgePtr'];counts=[]
    for a,b in zip(old_ptr[:-1],old_ptr[1:],strict=True):counts.append(int(keep[int(a):int(b)].sum()))
    result['edgeIndex']=batch['edgeIndex'][:,keep].clone();result['edgeAttr']=batch['edgeAttr'][keep].clone();result['edgeType']=batch['edgeType'][keep].clone()
    result['edgePtr']=torch.tensor([0]+list(__import__('itertools').accumulate(counts)),dtype=torch.long)
    return result


def perturb(batch,variant,registry):
    if variant not in VARIANTS:raise ValueError('P54W unregistered intervention')
    result=clone_batch(batch)
    if variant=='identity':return result
    if variant=='node-permutation':
        order=reverse_blocks(batch['graphPtr']);inverse=torch.empty_like(order);inverse[order]=torch.arange(len(order))
        for key in ('x','model','mode','xRawKind','graphIndex'):result[key]=batch[key][order].clone()
        result['edgeIndex']=inverse[batch['edgeIndex']];result['visitEntityIndex']=inverse[batch['visitEntityIndex']]
    elif variant=='edge-permutation':
        order=reverse_blocks(batch['edgePtr']);result['edgeIndex']=batch['edgeIndex'][:,order].clone()
        result['edgeAttr']=batch['edgeAttr'][order].clone();result['edgeType']=batch['edgeType'][order].clone()
    elif variant in NODE_GROUPS:result['x'][:,NODE_GROUPS[variant]]=0.
    elif variant=='edge-geometry-mean':result['edgeAttr'][:,EDGE_GEOMETRY]=0.
    elif variant=='global-mean':result['globalAttr'].zero_()
    else:
        names=registry['edge'];keep=torch.ones(len(batch['edgeType']),dtype=torch.bool)
        if variant=='all-edges-removed':keep.zero_()
        elif variant=='membership-edges-removed':
            for name in ('entity-to-visit','visit-to-entity'):keep &= batch['edgeType']!=names.index(name)
        elif variant=='sequence-edges-removed':
            for index,name in enumerate(names):
                if 'sequence-' in name or 'terminal-' in name:keep &= batch['edgeType']!=index
        result=filter_edges(batch,keep)
    if len(result['edgeType']) and not torch.equal(result['graphIndex'][result['edgeIndex'][0]],result['graphIndex'][result['edgeIndex'][1]]):
        raise ValueError('P54W transformed edge crosses graphs')
    return result


def forward(model,batch):
    model.eval()
    with torch.inference_mode():out=model(batch)
    n=len(batch['candidateId'])
    if list(out['capture'].shape)!=[n] or list(out['regression'].shape)!=[n,4]:raise ValueError('P54W prediction shape')
    if any(v.requires_grad or not torch.isfinite(v).all() for v in out.values()):raise ValueError('P54W nonfinite/gradient output')
    return out


def numeric(out,normalizer):
    # Do not clip the regression: sensitivity in physical output units remains visible.
    sigma,mean=[normalizer['regression'][0][k][0] for k in ('std','mean')]
    return torch.sigmoid(out['capture']).tolist(),[v*sigma+mean for v in out['regression'][:,0].tolist()]


def delta_summary(base_out,out,normalizer):
    p,t=numeric(base_out,normalizer);q,u=numeric(out,normalizer)
    diff_p=[abs(a-b) for a,b in zip(p,q,strict=True)];diff_t=[abs(a-b) for a,b in zip(t,u,strict=True)]
    return dict(meanAbsoluteCaptureProbabilityChange=sum(diff_p)/len(diff_p),maxAbsoluteCaptureProbabilityChange=max(diff_p),
        meanAbsoluteSuccessfulTimeChangeSeconds=sum(diff_t)/len(diff_t),maxAbsoluteSuccessfulTimeChangeSeconds=max(diff_t),
        maxAbsoluteTensorChange=max(float((out[k]-base_out[k]).abs().max()) for k in out),
        allcloseToOriginal=all(torch.allclose(out[k],base_out[k],atol=SPEC['controlAtol'],rtol=SPEC['controlRtol']) for k in out))


def batch_hash(batch):
    # Same byte contract as the frozen state hasher; avoid Python iteration over megabyte storages.
    result=hashlib.sha256()
    for name,value in sorted(batch.items()):
        if not isinstance(value,torch.Tensor):continue
        tensor=value.detach().cpu().contiguous().clone()
        result.update(prior.metrics.stable([name,str(tensor.dtype),list(tensor.shape)]).encode('utf8'))
        result.update(tensor.numpy().tobytes(order='C'))
    return result.hexdigest()


def pair_evidence(dataset,pairs,rows):
    by_id={g['candidateId']:g for g in dataset};pred={r['candidateId']:r for r in rows};result=[]
    for pair in pairs:
        a,b=[by_id[cid] for cid in pair['candidateIds']]
        useful=pair['rankingLabelMask'];truth=pair['firstMinusSecondSuccessfulTime'] if useful else None
        gap=pred[a['candidateId']]['successfulTime']-pred[b['candidateId']]['successfulTime']
        same={key:a[key]==b[key] for key in ('nodeRaw','nodeModel','nodeMode','edgeIndex','edgeRaw','edgeType','globalRaw')}
        result.append(dict(pairId=pair['pairId'],candidateIds=pair['candidateIds'],componentId=pair['componentId'],poolId=pair['poolId'],
            role=dataset.role,featureEquality=same,rankingLabelMask=useful,trueGapSeconds=truth,predictedGapSeconds=gap,
            concordanceCredit=(.5 if abs(gap)<=1e-5 else float(gap*truth>0)) if useful else None,
            absolutePredictedToTrueGapRatio=abs(gap/truth) if useful else None,formalTrainingEligible=False))
    return result


def path_distance(g,sequence_only=False,registry=None):
    starts=[i for i,row in enumerate(g['nodeRaw']) if row[1]==1 and row[23]==1]
    ends=[i for i,row in enumerate(g['nodeRaw']) if row[1]==1 and row[24]==1]
    if len(starts)!=1 or len(ends)!=1:raise ValueError('P54W start/MK identity')
    adjacency=defaultdict(list)
    for (a,b),ty in zip(g['edgeIndex'],g['edgeType'],strict=True):
        if sequence_only and not ('sequence-' in registry['edge'][ty] or 'terminal-' in registry['edge'][ty]):continue
        adjacency[a].append(b)
    queue=deque([(starts[0],0)]);seen={starts[0]}
    while queue:
        node,d=queue.popleft()
        if node==ends[0]:return d
        for nxt in adjacency[node]:
            if nxt not in seen:seen.add(nxt);queue.append((nxt,d+1))
    return None


def diagnose(directory,verify_only=False):
    directory,h,data=load_plan(directory);all_rows=[];summaries=[];pairs=[];checks=[]
    def check(name,passed):
        if not passed:raise ValueError('P54W gate: '+name)
        checks.append(name)
    with optimizer_guard():
        for seed in prior.SEEDS:
            for method in prior.METHODS:
                rid=f'{method}-{seed}';rd=ROOT/EXPERIMENT/'runs'/rid
                prior.verify_run(rd,base.file_sha(ROOT/EXPERIMENT/'protocol.json'),data,method,seed)
                ck=torch.load(rd/'selected.pt',map_location='cpu',weights_only=True)
                model=prior.build_model(method,data['train-new'].registry);model.load_state_dict(ck['stateDict'])
                before=prior.metrics.state_hash(model.state_dict())
                print('P54W frozen sensitivity '+rid,flush=True,file=__import__('sys').stderr)
                for role in graph.ROLES:
                    ds=data[role];batch=graph.collate(ds.graphs);original_hash=batch_hash(batch);baseline=forward(model,batch)
                    role_rows=[]
                    for variant in VARIANTS:
                        altered=perturb(batch,variant,ds.registry);out=forward(model,altered);delta=delta_summary(baseline,out,ds.normalizer)
                        if variant in ('identity','node-permutation','edge-permutation'):
                            check(rid+':'+role+':'+variant+':equivalence',delta['allcloseToOriginal'])
                        if method=='global-mlp' and variant!='global-mean':
                            check(rid+':'+role+':'+variant+':MLP-negative-control',all(torch.equal(out[k],baseline[k]) for k in out))
                        check(rid+':'+role+':'+variant+':no-source-mutation',batch_hash(batch)==original_hash)
                        p,t=numeric(out,ds.normalizer)
                        rows=[dict(runId=rid,role=role,variant=variant,candidateId=g['candidateId'],componentId=g['componentId'],
                            captureProbability=p[i],successfulTime=t[i],syntheticIntervention=variant not in ('identity','node-permutation','edge-permutation'),
                            physicalResultGenerated=False,formalTrainingEligible=False) for i,g in enumerate(ds)]
                        all_rows+=rows
                        summaries.append(dict(runId=rid,method=method,seed=seed,role=role,variant=variant,graphs=len(ds),**delta))
                        if variant=='identity':role_rows=rows
                    pairs.extend(dict(runId=rid,**p) for p in pair_evidence(ds,data['pairs'][role],role_rows))
                check(rid+':weights-unchanged',before==prior.metrics.state_hash(model.state_dict()))
                check(rid+':no-parameter-gradients',all(p.grad is None for p in model.parameters()))
    coverage=[]
    for role in graph.ROLES:
        ds=data[role]
        for g in ds:
            coverage.append(dict(candidateId=g['candidateId'],role=role,entityCount=g['entityCount'],visitCount=g['visitCount'],
                shortestStartToMKHops=path_distance(g),sequenceStartToMKHops=path_distance(g,True,ds.registry),
                rawVisitHeightRange=[min(row[3] for row in g['nodeRaw'] if row[1]),max(row[3] for row in g['nodeRaw'] if row[1])],
                reusedPhysicalEntities=int(g['globalRaw'][33]),formalTrainingEligible=False))
    pair_summary=[]
    for rid in prior.run_ids():
        for role in graph.ROLES:
            subset=[p for p in pairs if p['runId']==rid and p['role']==role];useful=[p for p in subset if p['rankingLabelMask']]
            pair_summary.append(dict(runId=rid,role=role,staticPairs=len(subset),usefulPairs=len(useful),
                usefulComponents=len({p['componentId'] for p in useful}),
                concordance=sum(p['concordanceCredit'] for p in useful)/len(useful),
                meanAbsolutePredictedToTrueGapRatio=sum(p['absolutePredictedToTrueGapRatio'] for p in useful)/len(useful),
                globalRawEqualPairs=sum(p['featureEquality']['globalRaw'] for p in subset),
                nodeRawDifferentPairs=sum(not p['featureEquality']['nodeRaw'] for p in subset),
                edgeIndexDifferentPairs=sum(not p['featureEquality']['edgeIndex'] for p in subset)))
    report=dict(version=VERSION,protocolSHA256=h,models=6,graphs=156,trainGraphs=120,validationGraphs=36,variants=len(VARIANTS),
        predictionRows=len(all_rows),pairEvidenceRows=len(pairs),controlAndPreservationChecks=len(checks),passedChecks=checks,
        allEngineeringChecksPassed=True,allModelsAndInputsUnchanged=True,finiteOutputs=True,optimizerSteps=0,newPhysicalRuns=0,
        trainingAuthorized=False,testOpened=False,formalTrainingEligible=False,webModelReplaced=False,
        sensitivity=summaries,pairSummary=pair_summary,
        limitations=['interventions are synthetic/OOD tensor edits, not legal geometry, physical routes, causal effects or new labels',
            'a nonzero response does not prove correct physics learning; a small response depends on scale and chosen intervention',
            'node/edge row permutation preserves graph semantics and should not be mistaken for changing planned visit order',
            'global pooling can use all nodes even with one message round; a long hop distance alone does not prove inability',
            'development VAL already used for selection;27 TRAIN and6 VAL useful pairs are correlated, not independent samples',
            'no altered-input accuracy/MAE selection or model promotion performed'])
    files={'diagnostic-report.json':base.encode(report),'prediction-sensitivity.jsonl':b''.join(base.encode(r) for r in all_rows),
        'pair-evidence.jsonl':b''.join(base.encode(r) for r in pairs),'graph-coverage.json':base.encode(coverage)}
    base.finite(report)
    for name,content in files.items():
        if verify_only and not (directory/name).exists():raise ValueError('P54W missing diagnostic output')
        prior.immutable(directory/name,content)
    manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in files})
    if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54W missing result manifest')
    prior.immutable(directory/'result-manifest.json',manifest)
    return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,models=6,graphs=156,variants=len(VARIANTS),
        predictionRows=len(all_rows),checks=len(checks),allEngineeringChecksPassed=True,optimizerSteps=0,newPhysicalRuns=0,testOpened=False,formalTrainingEligible=False)
