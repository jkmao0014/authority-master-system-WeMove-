"""Four-layer codec with the unchanged platform GNN backbone and masked loss."""
import math
from collections import defaultdict
import torch
from platform_ordered_graph_v2 import graph_from_row, fit_vocabulary
from platform_training import (PlatformOrderedGNN, GlobalMLP, fit_normalizer, normalize,
                               collate, masked_loss, predict, metrics, validate_targets)

SPEC = dict(version='unified-platform-ordered-training-v1', methods=['ordered-gnn','global-mlp'],
            seeds=[20261029,20261030,20261031], hidden=24, messageRounds=3, steps=1200,
            batchSize=16, learningRate=.001, optimizer='Adam', clipGradient=1., validationEvery=100,
            loss='unchanged masked capture BCE + standardized successful-time MSE',
            sampling='uniform shuffled full cycles; no class/outcome selection',
            checkpointSelection='minimum validation BCE + successful-time MSE/train-time variance; earliest tie',
            normalization='training rows only, population std, constant dimensions scale1',
            classificationThreshold=.5, threads=1, device='cpu', authorizedRuns=6, maximumOptimizerSteps=7200,
            hyperparameterSearch=False, retries=0, finalGNN='equal average of all three fixed GNN seeds',
            ranking='captureProbability>=0.5: maximum max(predictedSuccessfulTime_s,0); otherwise maximum probability; candidateId tie',
            rankingTask='same frozen resource fingerprint; >=2 routes, all class targets decided and >=1 success',
            rankingUtility='successful effective seconds; explicit failure contributes zero; censored tasks excluded',
            testOutcomesOpened=False, frontendReplacement=False)

def raw_graphs(inputs, vocabulary):
    out=[]
    for r in inputs:
        g=graph_from_row(r,vocabulary)
        counts={}
        for v in r['static']['visits']: counts[v['instanceId']]=counts.get(v['instanceId'],0)+1
        out.append(dict(candidateId=r['candidateId'],componentId=r['componentId'],resourceTaskId=r['resourceTaskId'],
            layers=len({v['baseLayer'] for v in r['static']['visits']}),reusedEntities=sum(n>1 for n in counts.values()),
            functional=sum(e['modelName']!='1.glb' for e in r['static']['entities']),
            x=torch.tensor(g['nodeRaw'],dtype=torch.float32),edgeAttr=torch.tensor(g['edgeRaw'],dtype=torch.float32),
            globalAttr=torch.tensor(g['globalRaw'],dtype=torch.float32),model=torch.tensor(g['nodeModel']),
            mode=torch.tensor(g['nodeMode']),edgeIndex=torch.tensor(g['edgeIndex']).T.contiguous(),edgeType=torch.tensor(g['edgeType']),
            unknownCategories=g['unknownCategories']))
    return out

@torch.no_grad()
def predictions(model,graphs,stats):
    out=predict(model,graphs,stats)
    for p,g in zip(out,graphs):
        p['resourceTaskId']=g['resourceTaskId']; p['reusedEntities']=g['reusedEntities']
    return out

def metric_block(preds,labels):
    m=metrics(preds,labels)
    rows=[(p,y) for p,y in zip(preds,labels) if y['classificationMask']]
    cm={name:0 for name in ('truePositive','trueNegative','falsePositive','falseNegative')}
    for p,y in rows:
        key=('truePositive' if y['captureLabel'] else 'falsePositive') if p['captureProbability']>=.5 else ('falseNegative' if y['captureLabel'] else 'trueNegative')
        cm[key]+=1
    m['confusion']=cm; m['accuracy']=(cm['truePositive']+cm['trueNegative'])/len(rows) if rows else None
    return m

def report_metrics(preds,labels):
    if [p['candidateId'] for p in preds]!=[y['candidateId'] for y in labels]: raise ValueError('prediction/label order mismatch')
    out=dict(overall=metric_block(preds,labels),byLayer={},byReuse={})
    for key,values,field in [('byLayer',(1,2,3,4),'layers'),('byReuse',(0,1,2,3),'reusedEntities')]:
        for n in values:
            rows=[(p,y) for p,y in zip(preds,labels) if p[field]==n]
            out[key][str(n)]=metric_block([p for p,y in rows],[y for p,y in rows])
    tasks=defaultdict(list)
    for p,y in zip(preds,labels): tasks[p['resourceTaskId']].append((p,y))
    details=[]; single=undecided=no_success=0
    for task,rows in sorted(tasks.items()):
        if len(rows)<2: single+=1; continue
        if any(not y['classificationMask'] for p,y in rows): undecided+=1; continue
        successful=[y['successfulEffectiveMotionTime_s'] for p,y in rows if y['timeRegressionMask']]
        if not successful: no_success+=1; continue
        eligible=[(p,y) for p,y in rows if p['captureProbability']>=.5]
        p,y=min(eligible or rows,key=lambda py:(-max(py[0]['predictedSuccessfulTime_s'],0.) if eligible else -py[0]['captureProbability'],py[0]['candidateId']))
        oracle=max(successful); utility=y['successfulEffectiveMotionTime_s'] if y['timeRegressionMask'] else 0.
        details.append(dict(resourceTaskId=task,total=len(rows),selected=p['candidateId'],selectedStatus=y['status'],
                            oracleTime_s=oracle,selectedUtility_s=utility,regret_s=oracle-utility))
    out['resourceTaskSelection']=dict(eligibleTasks=len(details),singleCandidateTasks=single,undecidedTasks=undecided,noSuccessfulCandidateTasks=no_success,
        selectedSuccessRate=sum(r['selectedStatus']=='success' for r in details)/len(details) if details else None,
        meanSelectedUtility_s=sum(r['selectedUtility_s'] for r in details)/len(details) if details else None,
        meanRegret_s=sum(r['regret_s'] for r in details)/len(details) if details else None,details=details,
        scope='same-resource frozen candidate pools only; no comparison across inventories; not global optimum')
    return out

def constants(graphs,labels):
    valid=[y for y in labels if y['classificationMask']]; times=[y['successfulEffectiveMotionTime_s'] for y in labels if y['timeRegressionMask']]
    p=sum(y['captureLabel'] for y in valid)/len(valid); t=sum(times)/len(times)
    return [dict(candidateId=g['candidateId'],componentId=g['componentId'],resourceTaskId=g['resourceTaskId'],layers=g['layers'],
                 reusedEntities=g['reusedEntities'],functional=g['functional'],captureProbability=p,predictedSuccessfulTime_s=t) for g in graphs]

def ensemble(prediction_sets):
    first=prediction_sets[0]
    if any([p['candidateId'] for p in ps]!=[p['candidateId'] for p in first] for ps in prediction_sets): raise ValueError('ensemble candidate order')
    return [dict(p,captureProbability=sum(ps[i]['captureProbability'] for ps in prediction_sets)/len(prediction_sets),
                 predictedSuccessfulTime_s=sum(ps[i]['predictedSuccessfulTime_s'] for ps in prediction_sets)/len(prediction_sets)) for i,p in enumerate(first)]
