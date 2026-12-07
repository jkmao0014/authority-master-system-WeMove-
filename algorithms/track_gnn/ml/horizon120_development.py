"""P54-D: bounded, validation-selected development training; no test reader."""
import copy
import hashlib
import io
import json
import math
import os
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import torch
from horizon120_observed_dataset import ROOT, Horizon120ObservedDataset, make_loader, load_artifacts
from horizon120_observed_graph import (Horizon120InterfaceGNN, Horizon120InterfaceMLP,
    REGRESSIONS, collate, finite, multitask_loss)

VERSION = 'horizon120-development-training-p54d-v1'
GRAPH = ROOT / 'ml/data/horizon120-observed-graph/p54c-v1/6c508967c02659ba'
GRAPH_HASH = '6c508967c02659ba4137888517c0a33a84b390c571b202beab3be20e68a65a0b'
SOURCE = ROOT / 'output/horizon120-observed-source/p54c-v1/949872d1c33dcf10'
PRIOR_QA = ROOT / 'output/horizon120-observed-qa/p54c-v1/2026-10-23T00-31-18-635Z'
PARENT = ROOT / 'ml/experiments/horizon120-development/p54d-v1'
METHODS = ('gnn', 'global-mlp')
SEEDS = (20261023, 20261024, 20261025)
SPEC = dict(hidden=24, epochs=60, batchSize=8, optimizer='Adam', learningRate=.001, weightDecay=0.,
    seeds=list(SEEDS), representativeSeed=SEEDS[0], classificationThreshold=.5,
    loss='P54C: sum of four masked standardized regression MSE + capture BCE + 0.1 failure CE',
    epochSelection='validation capture BCE + successful-time standardized MSE; earliest epoch on exact tie',
    architectureComparison='mean selected validation criterion over all three fixed seeds; representative seed is not selected',
    ranking='captureProbability * max(predictedSuccessfulEffectiveMotionTime, 0); descending, candidateId tie break',
    conditionalPairRanking='predicted successful time on dual-captured pairs with true gap >= 0.5 seconds',
    minimumPairGapSeconds=.5, pairPredictionTieToleranceSeconds=1e-5,
    splitRoles=['train-new', 'validation-new'], device='cpu', threads=1, deterministic=True,
    maxRuns=6, hyperparameterSearch=False, normalizationRefit=False, testOpeningAuthorized=False,
    webModelReplacement=False, formalTrainingEligible=False)
CODE = ('ml/horizon120_development.py', 'ml/train_horizon120_development.py',
        'scripts/run-horizon120-development.mjs')


def stable(value):
    finite(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value): return hashlib.sha256(value).hexdigest()
def file_sha(path): return digest(Path(path).read_bytes())
def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def text(value): return stable(value) + '\n'


def immutable(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    content = value.encode('utf8') if isinstance(value, str) else value
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('immutable artifact differs: ' + str(path))
        return
    with path.open('xb') as handle:
        handle.write(content); handle.flush(); os.fsync(handle.fileno())


def state_hash(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous().clone()
        result.update(stable([name, str(tensor.dtype), list(tensor.shape)]).encode('utf8'))
        result.update(bytes(tensor.untyped_storage()))
    return result.hexdigest()


def runtime():
    return dict(python=platform.python_version(), torch=str(torch.__version__), device='cpu')


def configure():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)


def load_data():
    # load_artifacts hashes the sealed features file, but never parses test labels.
    _, manifest, context, _, _, _ = load_artifacts(GRAPH)
    if manifest['contextHash'] != GRAPH_HASH:
        raise ValueError('fixed graph context hash')
    qa = read(PRIOR_QA / 'verification-report.json')
    for f, expected in read(PRIOR_QA / 'output-manifest.json')['files'].items():
        if file_sha(PRIOR_QA / f) != expected:
            raise ValueError('P54C QA manifest changed')
    if not qa['allEngineeringChecksPassed'] or qa['totalChecks'] != 1909 or not qa['readyForMinimalDevelopmentTraining'] or qa['modelTestOpened']:
        raise ValueError('P54C readiness prerequisite')
    for f, expected in qa['sourceHashes'].items():
        if file_sha(ROOT / f) != expected:
            raise ValueError('P54C QA source changed')
    data = {role: Horizon120ObservedDataset(GRAPH, role) for role in SPEC['splitRoles']}
    for field in ('candidateId', 'taskFamilyId', 'routeFamilyId', 'routeLineageId', 'structuralRootId', 'poolId'):
        if {g[field] for g in data['train-new'].graphs} & {g[field] for g in data['validation-new'].graphs}:
            raise ValueError('development lineage leakage: ' + field)
    if [len(data[r]) for r in SPEC['splitRoles']] != [72, 36]:
        raise ValueError('development split counts')
    # Static prelabel proofs are not a label source, including for test IDs.
    proof_file = SOURCE / 'split-and-hard-pair-audit.json'
    proof_sha = read(SOURCE / 'output-manifest.json')['files']['split-and-hard-pair-audit.json']
    if file_sha(proof_file) != proof_sha:
        raise ValueError('prelabel hard-pair proof changed')
    proofs = {tuple(sorted(pair)) for p in read(proof_file)['hardPairProofs'] for pair in p['pairs']}
    data['proofs'] = proofs
    data['context'] = context
    return data


def input_hashes():
    files = [GRAPH / 'data-manifest.json', PRIOR_QA / 'output-manifest.json',
             SOURCE / 'split-and-hard-pair-audit.json']
    files.extend(GRAPH / f for f in read(GRAPH / 'data-manifest.json')['files'])
    return {str(f.relative_to(ROOT)).replace('\\', '/'): file_sha(f) for f in files}


def run_ids(): return [f'{method}-{seed}' for seed in SEEDS for method in METHODS]


def prepare():
    configure(); data = load_data()
    protocol = dict(version=VERSION, graphContextHash=GRAPH_HASH, specification=SPEC, runtime=runtime(),
        inputHashes=input_hashes(), codeHashes={f: file_sha(ROOT / f) for f in CODE}, runOrder=run_ids(),
        splitCandidateIds={r: [g['candidateId'] for g in data[r].graphs] for r in SPEC['splitRoles']},
        counts=dict(train=72, validation=36, sealedTest=36),
        validSuccessfulTimeTargets={r: sum(g['labels']['regressionLossMask'][0] for g in data[r].graphs) for r in SPEC['splitRoles']},
        testLabelsRead=False, newRapierRuns=0, formalTrainingEligible=False)
    protocol_hash = digest(text(protocol).encode('utf8')); directory = PARENT / protocol_hash[:16]
    authorization = directory / 'authorization.json'
    frozen = read(authorization)['frozenAtUtc'] if authorization.exists() else datetime.now(timezone.utc).isoformat()
    contents = {'protocol.json': text(protocol), 'authorization.json': text(dict(protocolSHA256=protocol_hash,
        frozenAtUtc=frozen, authorizedRunIds=run_ids(), maxOptimizerSteps=3240,
        testOpeningAuthorized=False, formalTrainingEligible=False))}
    for f, value in contents.items(): immutable(directory / f, value)
    immutable(directory / 'plan-manifest.json', text(dict(protocolSHA256=protocol_hash,
        files={f: digest(value.encode('utf8')) for f, value in contents.items()})))
    return dict(output=str(directory.relative_to(ROOT)).replace('\\', '/'), protocolSHA256=protocol_hash,
                optimizerStepsThisInvocation=0, testOpened=False)


def load_plan(directory):
    directory = Path(directory).resolve()
    if directory.parent != PARENT.resolve(): raise ValueError('P54D output scope')
    manifest = read(directory / 'plan-manifest.json')
    protocol = read(directory / 'protocol.json')
    if directory.name != manifest['protocolSHA256'][:16] or file_sha(directory / 'protocol.json') != manifest['protocolSHA256']:
        raise ValueError('protocol hash mismatch')
    for f, expected in manifest['files'].items():
        if file_sha(directory / f) != expected: raise ValueError('frozen plan modified')
    if protocol['version'] != VERSION or protocol['specification'] != SPEC or protocol['runtime'] != runtime() or protocol['runOrder'] != run_ids():
        raise ValueError('frozen specification/runtime mismatch')
    for f, expected in protocol['codeHashes'].items():
        if file_sha(ROOT / f) != expected: raise ValueError('frozen code modified')
    if input_hashes() != protocol['inputHashes']: raise ValueError('frozen inputs modified')
    authorization = read(directory / 'authorization.json')
    if authorization['protocolSHA256'] != manifest['protocolSHA256'] or authorization['authorizedRunIds'] != run_ids() or authorization['testOpeningAuthorized']:
        raise ValueError('training authorization mismatch')
    return directory, manifest['protocolSHA256'], load_data()


def build_model(method, registry, hidden=24):
    if method == 'gnn': return Horizon120InterfaceGNN(registry, 136, hidden).cpu()
    if method == 'global-mlp': return Horizon120InterfaceMLP(registry, 136, hidden).cpu()
    raise ValueError('unknown method')


def ranks(values):
    result = [0.] * len(values); order = sorted(range(len(values)), key=lambda i: values[i]); i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]: j += 1
        for k in range(i, j): result[order[k]] = (i + j - 1) / 2
        i = j
    return result


def pearson(a, b):
    if len(a) < 2: return None
    x, y = [v - sum(a) / len(a) for v in a], [v - sum(b) / len(b) for v in b]
    denominator = math.sqrt(sum(v*v for v in x) * sum(v*v for v in y))
    return sum(u*v for u, v in zip(x, y, strict=True)) / denominator if denominator > 1e-12 else None


def regression_metrics(truth, predicted):
    finite([truth, predicted])
    if len(truth) != len(predicted): raise ValueError('regression correspondence')
    n = len(truth)
    return dict(n=n, MAE=sum(abs(a-b) for a,b in zip(truth,predicted))/n if n else None,
        RMSE=math.sqrt(sum((a-b)**2 for a,b in zip(truth,predicted))/n) if n else None,
        Pearson=pearson(truth,predicted), Spearman=pearson(ranks(truth),ranks(predicted)),
        negativePredictions=sum(v < 0 for v in predicted), emptyReason=None if n else 'no valid successful targets in this group')


def capture_metrics(truth, probability):
    finite([truth, probability])
    if len(truth) != len(probability) or any(y not in (0,1) for y in truth) or any(not 0 <= p <= 1 for p in probability):
        raise ValueError('capture values/correspondence')
    matrix = [[0,0],[0,0]]
    for y,p in zip(truth,probability): matrix[y][int(p >= SPEC['classificationThreshold'])] += 1
    tn,fp = matrix[0]; fn,tp = matrix[1]; n=len(truth); pos=tp+fn; neg=tn+fp
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/pos if pos else None
    # Average precision (step PR-AUC): group equal scores before adding area.
    ap=None
    if pos:
        seen=correct=0; ap=0.
        for p in sorted(set(probability), reverse=True):
            group=[y for y,q in zip(truth,probability) if p==q]; hits=sum(group)
            seen += len(group); correct += hits; ap += hits/pos * correct/seen
    auc = sum((p>q)+.5*(p==q) for y,p in zip(truth,probability) if y for z,q in zip(truth,probability) if not z)/(pos*neg) if pos and neg else None
    return dict(n=n, positives=pos, negatives=neg, Accuracy=(tn+tp)/n if n else None,
        BalancedAccuracy=(tp/pos+tn/neg)/2 if pos and neg else None, Precision=precision, Recall=recall,
        F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., ROCAUC=auc, PRAUC_AP=ap,
        Brier=sum((p-y)**2 for y,p in zip(truth,probability))/n if n else None,
        confusionMatrix=matrix, threshold=SPEC['classificationThreshold'])


def predictions(model, dataset):
    if dataset.role not in SPEC['splitRoles']: raise ValueError('test prediction not authorized')
    model.eval()
    with torch.no_grad(): output = model(collate(dataset.graphs))
    result=[]
    for i,g in enumerate(dataset.graphs):
        regression = [float(v) for v in output['regression'][i]]
        raw = [v*p['std'][0]+p['mean'][0] for v,p in zip(regression,dataset.normalizer['regression'],strict=True)]
        probability=float(torch.sigmoid(output['capture'][i])); logit=float(output['capture'][i])
        result.append(dict(candidateId=g['candidateId'], taskId=g['taskId'], poolId=g['poolId'], reservedRole=g['reservedRole'],
            mechanism=g['mechanism'], entityCount=g['entityCount'], visitCount=g['visitCount'], captureLogit=logit,
            captureProbability=probability, regressionStandardized=regression, regressionRaw=raw,
            failureLogits=[float(v) for v in output['failure'][i]],
            predictedFailureIndex=int(output['failure'][i].argmax()), selectionValue=probability*max(raw[0],0),
            formalTrainingEligible=False))
    validate_predictions(result,dataset.graphs); return result


def validate_predictions(predicted, graphs):
    finite(predicted)
    if len(predicted)!=len(graphs) or len({p['candidateId'] for p in predicted})!=len(predicted):
        raise ValueError('duplicate or missing predictions')
    for p,g in zip(predicted,graphs,strict=True):
        if any(p[k]!=g[k] for k in ('candidateId','taskId','poolId','reservedRole')) or p['reservedRole'] not in SPEC['splitRoles']:
            raise ValueError('prediction correspondence or sealed test')
        if not 0<=p['captureProbability']<=1 or len(p['regressionRaw'])!=4 or len(p['regressionStandardized'])!=4:
            raise ValueError('prediction shape or probability')


def selection_criterion(predicted, graphs):
    validate_predictions(predicted,graphs)
    bce = sum(max(p['captureLogit'],0)-p['captureLogit']*g['labels']['classificationRaw'][0]+math.log1p(math.exp(-abs(p['captureLogit']))) for p,g in zip(predicted,graphs))/len(graphs)
    valid=[(p,g) for p,g in zip(predicted,graphs) if g['labels']['regressionLossMask'][0]]
    if not valid: raise ValueError('validation has no successful time targets')
    mse=sum((p['regressionStandardized'][0]-g['labels']['regressionStandardized'][0])**2 for p,g in valid)/len(valid)
    return dict(value=bce+mse,captureBCE=bce,successfulTimeStandardizedMSE=mse)


def route_metrics(predicted,graphs,proofs):
    validate_predictions(predicted,graphs); pools=defaultdict(list)
    for p,g in zip(predicted,graphs): pools[g['poolId']].append((p,g))
    per_pool=[]; pair_rows=[]
    for pool,rows in sorted(pools.items()):
        ordered=sorted(rows,key=lambda r:(-r[0]['selectionValue'],r[0]['candidateId']))
        def utility(g): return g['labels']['regressionRaw'][0] if g['labels']['classificationRaw'][0] else 0.
        best=max(utility(g) for _,g in rows)
        per_pool.append(dict(poolId=pool,candidateCount=len(rows),trueBestSuccessfulTime=best,
            top1CandidateId=ordered[0][0]['candidateId'],top1Captured=bool(ordered[0][1]['labels']['classificationRaw'][0]),
            top3AnyCaptured=any(g['labels']['classificationRaw'][0] for _,g in ordered[:3]),
            top1TrueSuccessfulTime=utility(ordered[0][1]),top3BestTrueSuccessfulTime=max(utility(g) for _,g in ordered[:3]),
            regretSeconds=best-utility(ordered[0][1]),
            Spearman=pearson(ranks([utility(g) for _,g in rows]),ranks([p['selectionValue'] for p,_ in rows]))))
        for (p,g),(q,h) in combinations(rows,2):
            if not g['labels']['regressionMask'][0] or not h['labels']['regressionMask'][0]: continue
            gap=g['labels']['regressionRaw'][0]-h['labels']['regressionRaw'][0]
            if abs(gap)<SPEC['minimumPairGapSeconds']: continue
            predicted_gap=p['regressionRaw'][0]-q['regressionRaw'][0]
            tie=abs(predicted_gap)<=SPEC['pairPredictionTieToleranceSeconds']
            hard=tuple(sorted((g['candidateId'],h['candidateId']))) in proofs
            if hard and g['globalRaw']!=h['globalRaw']: raise ValueError('hard pair global parity changed')
            pair_rows.append(dict(poolId=pool,candidateIds=[g['candidateId'],h['candidateId']],
                trueGapSeconds=gap,predictedGapSeconds=predicted_gap,predictionTie=tie,
                concordanceCredit=.5 if tie else float(predicted_gap*gap>0),prelabelSpatialHardPair=hard))
    def pair_summary(rows):
        return dict(pairs=len(rows),pools=len({p['poolId'] for p in rows}),ties=sum(p['predictionTie'] for p in rows),
            concordance=sum(p['concordanceCredit'] for p in rows)/len(rows) if rows else None)
    return dict(pools=len(per_pool),top1CaptureRate=sum(r['top1Captured'] for r in per_pool)/len(per_pool),
        top3AnyCaptureRate=sum(r['top3AnyCaptured'] for r in per_pool)/len(per_pool),
        meanRegretSeconds=sum(r['regretSeconds'] for r in per_pool)/len(per_pool),
        sameInventoryCapturedPairs=pair_summary(pair_rows),
        spatialHardPairs=pair_summary([p for p in pair_rows if p['prelabelSpatialHardPair']]),
        perPool=per_pool,pairDetails=pair_rows,
        note='finite generated pools only, not search evaluation or global optimum; deterministic Top-K ties also reported in pair metrics')


def evaluate(predicted,dataset,proofs):
    graphs=dataset.graphs; validate_predictions(predicted,graphs)
    def metrics(rows):
        result=dict(capture=capture_metrics([g['labels']['classificationRaw'][0] for p,g in rows], [p['captureProbability'] for p,g in rows]))
        for j,name in enumerate(REGRESSIONS):
            valid=[(p,g) for p,g in rows if g['labels']['regressionLossMask'][j]]
            result[name]=regression_metrics([g['labels']['regressionRaw'][j] for p,g in valid],[p['regressionRaw'][j] for p,g in valid])
        return result
    result=metrics(list(zip(predicted,graphs))); result['selectionCriterion']=selection_criterion(predicted,graphs)
    result['routeSelection']=route_metrics(predicted,graphs,proofs)
    result['perMechanism']={k:metrics([(p,g) for p,g in zip(predicted,graphs) if g['mechanism']==k]) for k in sorted({g['mechanism'] for g in graphs})}
    result['perEntityCount']={str(k):metrics([(p,g) for p,g in zip(predicted,graphs) if g['entityCount']==k]) for k in sorted({g['entityCount'] for g in graphs})}
    truth=[g['labels']['classificationRaw'][1] for g in graphs]; estimate=[p['predictedFailureIndex'] for p in predicted]
    classes=range(len(dataset.registry['failure'])); scores=[]
    for c in classes:
        tp=sum(a==c and b==c for a,b in zip(truth,estimate)); fp=sum(a!=c and b==c for a,b in zip(truth,estimate)); fn=sum(a==c and b!=c for a,b in zip(truth,estimate))
        if tp+fp+fn: scores.append(2*tp/(2*tp+fp+fn))
    result['failureAuxiliary']=dict(Accuracy=sum(a==b for a,b in zip(truth,estimate))/len(truth),
        MacroF1=sum(scores)/len(scores),macroClasses='union of present truth and predicted classes',
        trueCounts=dict(Counter(dataset.registry['failure'][v] for v in truth)))
    finite(result); return result


def train_one(data,method,seed,*,epochs=None):
    configure(); torch.manual_seed(seed); model=build_model(method,data['train-new'].registry,SPEC['hidden'])
    initial=state_hash(model.state_dict()); optimizer=torch.optim.Adam(model.parameters(),lr=SPEC['learningRate'],weight_decay=SPEC['weightDecay'])
    loader=make_loader(data['train-new'],batch_size=SPEC['batchSize'],seed=seed)
    best_score=float('inf'); best=None; history=[]; steps=0
    for epoch in range(1,(epochs if epochs is not None else SPEC['epochs'])+1):
        model.train(); losses=[]
        for batch in loader:
            if set(batch['reservedRole'])!={'train-new'}: raise ValueError('optimizer may only consume train')
            optimizer.zero_grad(set_to_none=True); loss,_=multitask_loss(model(batch),batch); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
            optimizer.step(); steps+=1; losses.append(float(loss.detach()))
        predicted=predictions(model,data['validation-new']); score=selection_criterion(predicted,data['validation-new'].graphs)
        history.append(dict(epoch=epoch,trainMeanBatchLoss=sum(losses)/len(losses),validation=score))
        if score['value']<best_score:
            best_score=score['value']; best=copy.deepcopy(model.state_dict()); best_epoch=epoch
    model.load_state_dict(best)
    if state_hash(best)==initial: raise ValueError('optimizer failed to change weights')
    train_pred=predictions(model,data['train-new']); val_pred=predictions(model,data['validation-new'])
    report=dict(method=method,seed=seed,bestEpoch=best_epoch,epochs=len(history),optimizerSteps=steps,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=state_hash(best),weightsChanged=True,
        train=evaluate(train_pred,data['train-new'],data['proofs']),validation=evaluate(val_pred,data['validation-new'],data['proofs']),
        checkpointSelection='validation only',classificationThreshold=.5,gradientsFinite=True,testLabelsRead=False,
        formalTrainingEligible=False)
    return best,report,history,train_pred,val_pred


def run_files(directory):
    return ['selected.pt','report.json','learning-curves.json','train-predictions.jsonl','validation-predictions.jsonl']


def verify_run(directory,protocol_hash,data):
    manifest=read(directory/'run-manifest.json')
    if manifest['protocolSHA256']!=protocol_hash or set(manifest['files'])!=set(run_files(directory)):
        raise ValueError('run manifest mismatch')
    for f,expected in manifest['files'].items():
        if file_sha(directory/f)!=expected: raise ValueError('run artifact modified')
    checkpoint=torch.load(directory/'selected.pt',map_location='cpu',weights_only=True); report=read(directory/'report.json')
    if checkpoint['protocolSHA256']!=protocol_hash or checkpoint['method']!=report['method'] or checkpoint['seed']!=report['seed'] or checkpoint['epoch']!=report['bestEpoch']:
        raise ValueError('checkpoint metadata mismatch')
    if state_hash(checkpoint['stateDict'])!=report['selectedTensorStateSHA256']: raise ValueError('checkpoint state mismatch')
    history=read(directory/'learning-curves.json')
    earliest=min(history,key=lambda r:(r['validation']['value'],r['epoch']))
    if len(history)!=SPEC['epochs'] or report['epochs']!=SPEC['epochs'] or report['bestEpoch']!=earliest['epoch'] or report['optimizerSteps']!=540 or not report['weightsChanged']:
        raise ValueError('training budget/epoch selection mismatch')
    model=build_model(report['method'],data['train-new'].registry); model.load_state_dict(checkpoint['stateDict'])
    for role,name in [('train-new','train'),('validation-new','validation')]:
        prediction=predictions(model,data[role]); content=''.join(text(p) for p in prediction)
        if (directory/(name+'-predictions.jsonl')).read_text(encoding='utf8')!=content: raise ValueError('checkpoint prediction reproduction')
        if evaluate(prediction,data[role],data['proofs'])!=report[name]: raise ValueError('metric reproduction')
    return report


def aggregate(reports,data):
    def summary(values):
        avg=sum(values)/len(values)
        return dict(mean=avg,populationStd=math.sqrt(sum((v-avg)**2 for v in values)/len(values)),values=values)
    fields={'validationCriterion':lambda m:m['selectionCriterion']['value'],
        'captureAccuracy':lambda m:m['capture']['Accuracy'], 'captureBalancedAccuracy':lambda m:m['capture']['BalancedAccuracy'],
        'captureROCAUC':lambda m:m['capture']['ROCAUC'], 'successfulTimeMAE':lambda m:m[REGRESSIONS[0]]['MAE'],
        'capturedPairConcordance':lambda m:m['routeSelection']['sameInventoryCapturedPairs']['concordance'],
        'spatialHardPairConcordance':lambda m:m['routeSelection']['spatialHardPairs']['concordance'],
        'top1CaptureRate':lambda m:m['routeSelection']['top1CaptureRate'],'meanRegretSeconds':lambda m:m['routeSelection']['meanRegretSeconds']}
    summaries={method:{name:summary([getter(r['validation']) for r in reports if r['method']==method]) for name,getter in fields.items()} for method in METHODS}
    selected=min(METHODS,key=lambda m:(summaries[m]['validationCriterion']['mean'],m))
    representatives={r['method']:r for r in reports if r['seed']==SPEC['representativeSeed']}
    # Pure train-frequency/mean baseline has zero learned spatial information.
    train=data['train-new']; validation=data['validation-new']; frequency=sum(g['labels']['classificationRaw'][0] for g in train.graphs)/len(train)
    failure=Counter(g['labels']['classificationRaw'][1] for g in train.graphs).most_common(1)[0][0]
    constants=[]
    for g in validation.graphs:
        raw=[p['mean'][0] for p in train.normalizer['regression']]
        constants.append(dict(candidateId=g['candidateId'],taskId=g['taskId'],poolId=g['poolId'],reservedRole=g['reservedRole'],
            captureProbability=frequency,captureLogit=math.log(frequency/(1-frequency)),regressionRaw=raw,regressionStandardized=[0.]*4,
            predictedFailureIndex=failure,selectionValue=frequency*raw[0]))
    return dict(version=VERSION,comparisons=summaries,validationSelectedArchitecture=selected,
        representativeSeed=SPEC['representativeSeed'],representatives=representatives,
        trainOnlyConstantBaseline=evaluate(constants,validation,data['proofs']),
        limitations=['validation selected epochs; not independent test performance',
            'only 72 training routes, 36 validation routes and 11 validation successes',
            '6 spatial hard pairs in 3 validation pools; pairs are correlated',
            'straight-fed validation has no captures; success-time error is undefined there',
            'same inventory finite pools, not online beam-search evaluation',
            'no production release, web replacement, global-optimality or paper-final claim'],
        testOpened=False,webModelReplaced=False,formalTrainingEligible=False)


def train(directory,verify_only=False):
    configure(); directory,protocol_hash,data=load_plan(directory); reports=[]; new_steps=0
    for seed in SEEDS:
        for method in METHODS:
            destination=directory/f'{method}-{seed}'
            if not (destination/'run-manifest.json').exists():
                if verify_only: raise ValueError('missing completed training run')
                state,report,history,tr,va=train_one(data,method,seed)
                buffer=io.BytesIO(); torch.save(dict(protocolSHA256=protocol_hash,method=method,seed=seed,epoch=report['bestEpoch'],stateDict=state),buffer)
                contents={'selected.pt':buffer.getvalue(),'report.json':text(report),'learning-curves.json':text(history),
                    'train-predictions.jsonl':''.join(text(p) for p in tr),'validation-predictions.jsonl':''.join(text(p) for p in va)}
                for f,content in contents.items(): immutable(destination/f,content)
                immutable(destination/'run-manifest.json',text(dict(protocolSHA256=protocol_hash,
                    files={f:digest(v.encode('utf8') if isinstance(v,str) else v) for f,v in contents.items()})))
                new_steps+=report['optimizerSteps']
                print(text(dict(progress=f'{method}-{seed}',epoch=report['bestEpoch'],optimizerSteps=report['optimizerSteps'])).strip(),flush=True)
            reports.append(verify_run(destination,protocol_hash,data))
    comparison=aggregate(reports,data)
    quality=dict(version=VERSION,allEngineeringChecksPassed=True,completedRuns=6,totalOptimizerSteps=3240,
        splitCounts=dict(train=72,validation=36,testSealed=36),successfulTimeTargets=dict(train=35,validation=11),
        graphContextHash=GRAPH_HASH,protocolSHA256=protocol_hash,normalizationFitRole='train-new',
        unknownCategories=0,nonfiniteValues=0,finiteGradients=True,checkpointPredictionsAndMetricsReproduced=True,
        validationOnlyEpochSelection=True,representativeSeedPredeclared=True,trainingWeightCopiesSeparate=True,
        newRapierRuns=0,testLabelDecryptions=0,testOpened=False,webModelReplaced=False,
        readyForOfflineErrorAnalysis=True,readyForProductionOrSearchReplacement=False,formalTrainingEligible=False)
    contents={'comparison.json':text(comparison),'training-quality-report.json':text(quality)}
    for f,value in contents.items(): immutable(directory/f,value)
    files=list(contents)+['protocol.json','authorization.json','plan-manifest.json']
    files += [f'{m}-{s}/{f}' for s in SEEDS for m in METHODS for f in run_files(directory)+['run-manifest.json']]
    immutable(directory/'output-manifest.json',text(dict(protocolSHA256=protocol_hash,files={f:file_sha(directory/f) for f in sorted(files)})))
    return dict(output=str(directory.relative_to(ROOT)).replace('\\','/'),completedRuns=6,
        optimizerStepsThisInvocation=new_steps,totalOptimizerSteps=3240,
        validationSelectedArchitecture=comparison['validationSelectedArchitecture'],testOpened=False,formalTrainingEligible=False)
