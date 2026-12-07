"""Pinned, fixed-budget fresh training; never promotes a model or relabels physics."""
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
import torch
from torch.nn import functional as F
from rendered_pose3d_features_v1 import graph_from_route, graph_from_decision, VERSION
from rendered_pose3d_gnn_v1 import (Pose3DGNN, tensor_graph, batch_graphs, decoded,
                                   supervised_loss, preference_score, MODEL_VERSION, EDGE_TYPES)

ROOT = Path(__file__).resolve().parents[1]
DATA = 'output/rendered-bore-observer-audit/v2/56768c26-e51e-4ec7-ba83-95ad1eb41493'
ROLES = ('fit', 'internal-development')
SPEC = dict(version=MODEL_VERSION, seeds=[2026111001, 2026111002, 2026111003],
            steps=400, batchPerTask=24, hidden=32, rounds=2, learningRate=.001,
            weightDecay=.0001, gradientClip=2., rankLossWeight=.25, rankTemperature_s=.1,
            selection='final fixed step; equal ensemble of ALL three predetermined seeds',
            initializer='fresh; no old yaw-only checkpoint',
            normalization='frozen physical scales from static converter; no fitted statistics',
            tasks=['route-class', 'route-time', 'action-class', 'action-time'],
            weighting='equal physical layout per task; class tasks additionally equal positive/negative mass',
            pairWeighting='equal state group; observed comparisons only',
            timeTarget='successful moving time of one observed FULL completion, not elapsed capture or remaining optimal time',
            decisionMasks='729 demonstrations excluded from classification; positive witness times usable for regression',
            failureMeaning='observed failed continuation, not action infeasibility',
            independentTest=False, onlinePromotion=False)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')


def verify(pins):
    for file, expected in pins.items():
        assert sha(ROOT/file) == expected, 'changed pinned file: '+file


def deployment_guards():
    """Pin existing checkpoints themselves, in addition to the deployment pointers."""
    active=read(ROOT/'assets/data/rendered-kit16/v1/active-deployment.json')
    deployment_file=ROOT/active['directory']/'deployment.json'
    assert sha(deployment_file)==active['deploymentSHA256']
    deployed=read(deployment_file)
    versions=list(deployed['models'].values())+[read(ROOT/'assets/data/rendered-kit16/v1/v085-training-v4.json')]
    pins={deployment_file.relative_to(ROOT).as_posix():sha(deployment_file)}
    for version in versions:
        directory=ROOT/version['directory'];manifest=directory/'review-manifest.json'
        assert sha(manifest)==version['manifestSHA256']
        pins[manifest.relative_to(ROOT).as_posix()]=sha(manifest)
        for file,h in read(manifest)['files'].items():
            pins[(directory/file).relative_to(ROOT).as_posix()]=h
    # Record current working-tree hashes; this experiment must not mutate either app.
    for file in deployed['sourcePins']:
        pins[file]=sha(ROOT/file)
    platform_dir=Path(deployed['platformDirectory'])
    for file in deployed['platformPins']:
        path=platform_dir/file
        pins[str(path)]=sha(path)
    return pins


def prepare(folder):
    contexts = {(r['sourceDataset'], r['id']): r for r in read(folder/'contexts.json')['contexts']}
    samples, feature_roles, physical_roles, structures = [], {}, {}, defaultdict(set)
    for kind in ('routes', 'decisions'):
        inputs, labels = rows(folder/(kind+'.inputs.jsonl')), rows(folder/(kind+'.labels.jsonl'))
        label_map = {r['sampleId']: r for r in labels}
        assert len(label_map) == len(labels) == len(inputs)
        for inp in inputs:
            label = label_map[inp['sampleId']]
            assert label['observerVersion'] == 'rendered-multilayer-declared-gates-contacted-bore-v2'
            assert label['qualificationVersion'] == 'rendered-six-setting-integer-observer-clock-v4'
            context = contexts[label['sourceDataset'], inp['layoutId']]
            role, physical = inp['role'], context['physicalKey']
            assert role in ROLES and context['role'] == role
            assert physical not in physical_roles or physical_roles[physical] == role
            physical_roles[physical] = role
            structures[context['structureKey']].add(role)
            graph = graph_from_route(inp['input']) if kind == 'routes' else graph_from_decision(**inp['input'])
            key = kind+hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            assert key not in feature_roles or feature_roles[key] == role, 'cross-role actual feature alias'
            feature_roles[key] = role
            route = kind == 'routes'
            y = label['admissibleLabel'] if route else label['admissibleWitnessLabel']
            target = label['successfulMovingTime_s'] if route else label['observedFullCompletionMovingTime_s']
            cls = label['classificationMask']
            tm = label['timeRegressionMask'] if route else y == 1 and target is not None
            if not route:
                assert not label['optimalActionMask'] and not label['infeasibilityMask']
                assert not label['demonstrationOnly'] or not cls
            assert not tm or (y == 1 and target is not None and target > 0)
            samples.append(dict(kind=kind, id=inp['sampleId'], role=role, physical=physical,
                                structure=context['structureKey'], layers=context['layers'],
                                stateKey=inp.get('stateKey'), graph=tensor_graph(graph), featureKey=key,
                                classificationMask=cls, timeMask=tm, y=y, time=target))
    ids = {(s['kind'], s['id']): i for i, s in enumerate(samples)}
    pairs = []
    for p in rows(folder/'pairs.labels.jsonl'):
        if not p['rankingMask']:
            continue
        assert not p['optimalActionClaim'] and p['role'] == 'fit'
        a, b = ids['decisions', p['a']], ids['decisions', p['b']]
        assert samples[a]['role'] == samples[b]['role'] == 'fit'
        assert samples[a]['stateKey'] == samples[b]['stateKey'] == p['stateKey']
        assert samples[a]['classificationMask'] and samples[b]['classificationMask']
        winner, loser = (a, b) if p['winner'] == p['a'] else (b, a)
        assert p['winner'] in (p['a'], p['b'])
        pairs.append(dict(winner=winner, loser=loser, stateKey=p['stateKey'], reason=p['reason']))
    states = {r: {s['stateKey'] for s in samples if s['role'] == r and s['kind'] == 'decisions'} for r in ROLES}
    audit = dict(graphs=len(samples), counts=dict(Counter(s['kind']+':'+s['role'] for s in samples)),
                 physicalLayouts=len(physical_roles), physicalByRole=dict(Counter(physical_roles.values())),
                 uniqueFeatureGraphs=len(feature_roles), crossRoleFeatureAliases=0,
                 crossRolePhysicalAliases=0, crossRoleStructures=sum(len(v)>1 for v in structures.values()),
                 crossRolePartialStates=len(states['fit'] & states['internal-development']),
                 demonstrationClassificationDisabled=sum(s['kind']=='decisions' and not s['classificationMask'] for s in samples),
                 explicitDecisionClassification=sum(s['kind']=='decisions' and s['classificationMask'] for s in samples),
                 rankablePairs=len(pairs), independentTest=False)
    return samples, pairs, audit


def eligible(samples, task, role='fit'):
    kind = 'routes' if task.startswith('route') else 'decisions'
    mask = 'classificationMask' if task.endswith('class') else 'timeMask'
    return [i for i, s in enumerate(samples) if s['role'] == role and s['kind'] == kind and s[mask]]


def physical_weights(samples, indices, balance=False):
    counts = Counter(samples[i]['physical'] for i in indices)
    values = [1/counts[samples[i]['physical']] for i in indices]
    if balance:
        mass = Counter()
        for i, w in zip(indices, values):
            mass[samples[i]['y']] += w
        assert set(mass) == {0, 1}
        values = [w/mass[samples[i]['y']] for i, w in zip(indices, values)]
    total = sum(values)
    return [w/total for w in values]


def predict(net, samples):
    net.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(samples), 64):
            output.append(net(batch_graphs([s['graph'] for s in samples[start:start+64]])))
    return torch.cat(output)


def decoded_predictions(output):
    d = decoded(output)
    return [dict(routeProbability=float(d['routeProbability'][i]),
                 routeMovingTime_s=float(d['routeMovingTime_s'][i]),
                 actionProbability=float(d['actionProbability'][i]),
                 actionWitnessMovingTime_s=float(d['actionWitnessMovingTime_s'][i])) for i in range(len(output))]


def evaluate(pred, samples, role):
    report = {}
    for kind in ('routes', 'decisions'):
        inds = [i for i, s in enumerate(samples) if s['kind']==kind and s['role']==role]
        cls = [i for i in inds if samples[i]['classificationMask']]
        timed = [i for i in inds if samples[i]['timeMask']]
        prefix = 'route' if kind=='routes' else 'action'
        timekey = 'routeMovingTime_s' if kind=='routes' else 'actionWitnessMovingTime_s'
        result = dict(contexts=len(inds), uniquePhysicalLayouts=len({samples[i]['physical'] for i in inds}),
                      classifiedContexts=len(cls), timedContexts=len(timed))
        if cls:
            weights = physical_weights(samples, cls)
            confusion = {k:0. for k in ('TP', 'TN', 'FP', 'FN')}
            for i, w in zip(cls, weights):
                positive, target = pred[i][prefix+'Probability'] >= .5, samples[i]['y'] == 1
                confusion[('T' if positive==target else 'F')+('P' if positive else 'N')] += w
            tp, tn, fp, fn = (confusion[k] for k in ('TP', 'TN', 'FP', 'FN'))
            classes = {samples[i]['y'] for i in cls}
            result.update(classLabels=sorted(classes), physicalWeightedConfusion=confusion,
                          successRecall=tp/(tp+fn) if tp+fn else None,
                          failureRecall=tn/(tn+fp) if tn+fp else None,
                          balancedAccuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if classes=={0,1} else None,
                          accuracy=tp+tn if classes=={0,1} else None,
                          brier=sum(w*(pred[i][prefix+'Probability']-samples[i]['y'])**2 for i,w in zip(cls,weights)))
        if timed:
            weights = physical_weights(samples, timed)
            result.update(movingTimeMAE_s=sum(w*abs(pred[i][timekey]-samples[i]['time']) for i,w in zip(timed, weights)),
                          movingTimeRMSE_s=math.sqrt(sum(w*(pred[i][timekey]-samples[i]['time'])**2 for i,w in zip(timed,weights))),
                          targetRange_s=[min(samples[i]['time'] for i in timed), max(samples[i]['time'] for i in timed)])
            result['timeMAEByLayer_s'] = {str(layer): sum(w*abs(pred[i][timekey]-samples[i]['time']) for i,w in zip(timed,weights) if samples[i]['layers']==layer)/sum(w for i,w in zip(timed,weights) if samples[i]['layers']==layer) for layer in sorted({samples[i]['layers'] for i in timed})}
        report[kind] = result
    return report


def pair_metrics(pred, pairs):
    counts = Counter(p['stateKey'] for p in pairs)
    correct = ties = weighted = total = 0.
    details = []
    for p in pairs:
        score = lambda i: pred[i]['actionProbability']*pred[i]['actionWitnessMovingTime_s']
        delta = score(p['winner'])-score(p['loser'])
        outcome = 1. if delta > 1e-8 else .5 if abs(delta)<=1e-8 else 0.
        correct += int(outcome==1); ties += int(outcome==.5)
        weighted += outcome/counts[p['stateKey']]; total += 1/counts[p['stateKey']]
        details.append(dict(**p, scoreDifference_s=delta, correct=outcome))
    return dict(scope='FIT training diagnostic only; no held-out sibling pairs', pairs=len(pairs),
                states=len(counts), correct=int(correct), ties=int(ties),
                accuracyWithHalfCreditTies=(correct+.5*ties)/len(pairs),
                stateBalancedAccuracy=weighted/total, details=details)


def constant_baseline(samples):
    out = [dict() for _ in samples]
    constants = {}
    for prefix in ('route', 'action'):
        timed = eligible(samples, prefix+'-time')
        weights = physical_weights(samples, timed)
        accumulated, median = 0., None
        for i, w in sorted(zip(timed, weights), key=lambda z:samples[z[0]]['time']):
            accumulated += w
            if accumulated >= .5:
                median = samples[i]['time']; break
        classified = eligible(samples, prefix+'-class')
        cw = physical_weights(samples, classified)
        prior = sum(w*samples[i]['y'] for i,w in zip(classified,cw))
        constants[prefix] = dict(fitPhysicalWeightedMedian_s=median, fitPhysicalWeightedSuccessPrior=prior)
        for r in out:
            r[prefix+'Probability'] = prior
            r['routeMovingTime_s' if prefix=='route' else 'actionWitnessMovingTime_s'] = median
    return out, constants


def train(seed, samples, pairs, out):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = Pose3DGNN(hidden=SPEC['hidden'], rounds=SPEC['rounds'])
    initial = {k:v.clone() for k,v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=SPEC['learningRate'], weight_decay=SPEC['weightDecay'])
    tasks = {}
    for task in SPEC['tasks']:
        indices = eligible(samples, task)
        tasks[task] = (indices, physical_weights(samples, indices, balance=task.endswith('class')))
    pair_counts = Counter(p['stateKey'] for p in pairs)
    pair_weights = torch.tensor([1/pair_counts[p['stateKey']] for p in pairs])
    pair_weights /= pair_weights.sum()
    histories = []
    start = time.perf_counter()
    for step in range(1, SPEC['steps']+1):
        net.train(); opt.zero_grad()
        selections, bounds, start_at = [], {}, 0
        for task, (indices, weights) in tasks.items():
            picked = rng.choices(indices, weights=weights, k=SPEC['batchPerTask'])
            selections.extend(picked); bounds[task]=(start_at, start_at+len(picked)); start_at+=len(picked)
        rank_start = len(selections)
        selections.extend(i for p in pairs for i in (p['winner'], p['loser']))
        output = net(batch_graphs([samples[i]['graph'] for i in selections]))
        losses = {}
        for task, (a,b) in bounds.items():
            target = torch.tensor([samples[i]['y' if task.endswith('class') else 'time'] for i in selections[a:b]], dtype=torch.float32)
            losses[task] = supervised_loss(output[a:b], target, task)
        score = preference_score(output[rank_start:]).reshape(-1,2)
        losses['rank'] = (F.softplus(-(score[:,0]-score[:,1])/SPEC['rankTemperature_s'])*pair_weights).sum()
        loss = sum(losses[t] for t in SPEC['tasks'])+SPEC['rankLossWeight']*losses['rank']
        assert torch.isfinite(loss), 'nonfinite loss'
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), SPEC['gradientClip'])
        assert torch.isfinite(norm), 'nonfinite gradient'
        opt.step()
        if step == 1 or step % 100 == 0:
            entry = dict(step=step, loss=float(loss.detach()), **{k:float(v.detach()) for k,v in losses.items()})
            histories.append(entry)
            print(json.dumps(dict(seed=seed, elapsed_s=round(time.perf_counter()-start,2), **entry)), flush=True)
    net.eval()
    output = predict(net, samples)
    checkpoint = dict(modelVersion=MODEL_VERSION, featureVersion=VERSION, edgeTypes=EDGE_TYPES,
                      spec=SPEC, seed=seed, selectedStep=SPEC['steps'], state_dict=net.state_dict(),
                      protocolSHA256=sha(out/'protocol.json'))
    member = out/str(seed); member.mkdir()
    torch.save(checkpoint, member/'model.pt')
    # Reload independently and replay every graph before accepting this run.
    saved = torch.load(member/'model.pt', weights_only=True)
    replay = Pose3DGNN(hidden=saved['spec']['hidden'], rounds=saved['spec']['rounds'])
    replay.load_state_dict(saved['state_dict']); replay.eval()
    assert torch.equal(output, predict(replay, samples)), 'checkpoint replay mismatch'
    changed = sum(not torch.equal(v, initial[k]) for k,v in net.state_dict().items())
    assert changed > 0
    info = dict(seed=seed, selectedStep=SPEC['steps'], optimizerSteps=SPEC['steps'],
                elapsed_s=time.perf_counter()-start, changedTensors=changed, checkpointReplayExact=True)
    write(member/'history.json', histories); write(member/'audit.json', info)
    pred = decoded_predictions(output)
    write(member/'metrics.json', dict(byRole={r:evaluate(pred,samples,r) for r in ROLES}, fitPairs=pair_metrics(pred,pairs)))
    return pred, info


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data', default=DATA)
    args=parser.parse_args()
    folder=ROOT/args.data
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    delivery=read(folder/'delivery.json')
    pins={**delivery['artifactPins'], **delivery['sourcePins'], **delivery['guardPins'],
          **read(folder/'raw-evidence-pins.json')['pins'], **deployment_guards()}
    pins[(folder/'delivery.json').relative_to(ROOT).as_posix()]=sha(folder/'delivery.json')
    verify(pins)
    samples,pairs,audit=prepare(folder)
    assert audit['graphs']==1055 and audit['physicalLayouts']==73 and len(pairs)==22
    sources=['ml/rendered_pose3d_gnn_v1.py','ml/train_rendered_pose3d_v1.py',
             'ml/rendered_pose3d_features_v1.py','tests/rendered_pose3d_training_v1_test.py']
    protocol=dict(spec=SPEC, dataset=args.data, dataAudit=audit, datasetPins=pins,
                  sourcePins={f:sha(ROOT/f) for f in sources},
                  runtime=dict(python=platform.python_version(),torch=torch.__version__,device='cpu',threads=1),
                  frozenBeforeOptimizer=True, independentTest=False, evaluationUse='report after training; no seed/checkpoint/hyperparameter selection',
                  protectedScope='no changes to physics, old data, old checkpoints, online adapter or platform',
                  limits=['development has nine positive layouts and zero failures',
                          'rankable action comparisons are all fit; no held-out action ranking test',
                          'seed layout/bearings supplied by demonstrations; no from-empty planning test',
                          'no optimal-action labels or global optimality claims'])
    out=ROOT/'ml/experiments/rendered-pose3d/v1'/str(uuid.uuid4());out.mkdir(parents=True)
    write(out/'protocol.json',protocol)
    print(json.dumps(dict(stage='frozen-before-optimizer',directory=str(out),audit=audit)),flush=True)
    members=[train(seed,samples,pairs,out) for seed in SPEC['seeds']]
    pred=[{k:sum(m[0][i][k] for m in members)/len(members) for k in members[0][0][i]} for i in range(len(samples))]
    baseline,constants=constant_baseline(samples)
    results=dict(version=MODEL_VERSION, trained=True, deployed=False, spec=SPEC, dataAudit=audit,
                 members=[m[1] for m in members], ensemble={r:evaluate(pred,samples,r) for r in ROLES},
                 constantBaseline=dict(fitConstants=constants,byRole={r:evaluate(baseline,samples,r) for r in ROLES}),
                 fitPairs=pair_metrics(pred,pairs), independentTest=False, onlinePhysicsRuns=0,
                 onlinePlannerEvaluated=False, fromEmptyPlanningEvaluated=False,
                 sameTaskOldModelComparison=False,
                 reasonNoOldAccuracyComparison='Old yaw-only checkpoint uses a different feature and label contract; old accuracy is not comparable.')
    write(out/'report.json',results)
    dev=results['ensemble']['internal-development']['routes']
    base_dev=results['constantBaseline']['byRole']['internal-development']['routes']
    note=(f'# Full-3D GNN offline baseline\n\n'
          f'Trained three fresh seeds, {SPEC["steps"]} steps each; all final checkpoints equally ensembled. No deployment.\n\n'
          f'Data: 73 physical layouts (fit: 50 successes + 14 failures; internal development: 9 successes only). '
          f'The 1055 graph inputs are inventory/partial-state contexts, not 1055 independent tracks.\n\n'
          f'Internal-development full-route moving-time MAE: {dev["movingTimeMAE_s"]:.6f} s; '
          f'fit-only constant median baseline: {base_dev["movingTimeMAE_s"]:.6f} s. '
          f'Success recall: {dev["successRecall"]:.2%}. '
          f'No balanced accuracy or failure recall is available on this positive-only development split.\n\n'
          f'Observed-witness action pairs: {results["fitPairs"]["correct"]}/{len(pairs)} correctly ordered '
          f'on FIT data only; this is a training diagnostic, not held-out planning performance.\n\n'
          f'This baseline includes full 3x3 body rotations, world ports, real 16-body stock and bearing/reuse relations. '
          f'Demonstration classification masks remain disabled. Action targets describe one observed full completion; '
          f'they do not establish an optimal action, impossibility, or from-empty planning ability.\n\n'
          f'No new physics runs, online search comparison, old-yaw-model accuracy comparison, or platform replacement. '
          f'Next evaluation must compare bounded search under the same inventory/budget and verify outputs with frozen physics.\n\n'
          f'Files: protocol.json (frozen before optimizer), report.json, predictions.jsonl, '
          f'per-seed model.pt/history.json/metrics.json, audit.json, manifest.json.\n')
    with (out/'README.md').open('x',encoding='utf-8') as f:
        f.write(note)
    with (out/'predictions.jsonl').open('x',encoding='utf-8') as f:
        for s,p in zip(samples,pred):
            r={k:v for k,v in s.items() if k!='graph'}
            f.write(json.dumps(dict(**r,prediction=p),ensure_ascii=False,allow_nan=False)+'\n')
    verify(pins);verify(protocol['sourcePins'])
    write(out/'audit.json',dict(passed=True,pinnedFilesVerified=len(pins),sourcePinsVerified=True,
                              checkpointsReplayed=3,actualOptimizerSteps=3*SPEC['steps'],
                              fitOnlySampling=True,classificationMasksPreserved=True,physicalLayoutBalanced=True,
                              oldWeightsAndDeploymentUnchanged=True,physicsUnchanged=True,newPhysicsRuns=0))
    write(out/'manifest.json',dict(passed=True,files={f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()}))
    print(json.dumps(dict(finished=True,directory=str(out),ensemble=results['ensemble'],
                         constantBaseline=results['constantBaseline'],
                         fitPairs={k:v for k,v in results['fitPairs'].items() if k!='details'})),flush=True)


if __name__=='__main__':
    main()
