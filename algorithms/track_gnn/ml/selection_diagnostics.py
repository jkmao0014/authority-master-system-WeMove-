"""Outcome-free selectors and transparent threshold diagnostics."""
import math
from collections import defaultdict

def classify(predictions,labels,threshold=.5):
    if [p['candidateId'] for p in predictions]!=[y['candidateId'] for y in labels]: raise ValueError('candidate order mismatch')
    rows=[(p,y) for p,y in zip(predictions,labels) if y['classificationMask']]
    tp=tn=fp=fn=0
    for p,y in rows:
        guess=p['captureProbability']>=threshold
        if y['captureLabel']:
            if guess: tp+=1
            else: fn+=1
        elif guess: fp+=1
        else: tn+=1
    return dict(classified=len(rows),threshold=threshold,truePositive=tp,trueNegative=tn,falsePositive=fp,falseNegative=fn,
        balancedAccuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None,
        successRecall=tp/(tp+fn) if tp+fn else None,failureRecall=tn/(tn+fp) if tn+fp else None)

def probability_distribution(values):
    if not values: return dict(count=0)
    xs=sorted(values)
    def quantile(q):
        i=(len(xs)-1)*q; a=int(i); return xs[a]+(xs[min(a+1,len(xs)-1)]-xs[a])*(i-a)
    return dict(count=len(xs),minimum=xs[0],q25=quantile(.25),median=quantile(.5),q75=quantile(.75),maximum=xs[-1],mean=sum(xs)/len(xs))

def auc(predictions,labels):
    pos=[p['captureProbability'] for p,y in zip(predictions,labels) if y['classificationMask'] and y['captureLabel']==1]
    neg=[p['captureProbability'] for p,y in zip(predictions,labels) if y['classificationMask'] and y['captureLabel']==0]
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg)) if pos and neg else None

def choose(rows,policy):
    if not rows: raise ValueError('empty resource task')
    if policy=='legacy-threshold-time':
        eligible=[p for p in rows if p['captureProbability']>=.5]
        return min(eligible or rows,key=lambda p:(-max(p['predictedSuccessfulTime_s'],0.) if eligible else -p['captureProbability'],p['candidateId']))
    if policy=='probability-first': key=lambda p:(-p['captureProbability'],-max(p['predictedSuccessfulTime_s'],0.),p['candidateId'])
    elif policy=='expected-time': key=lambda p:(-p['captureProbability']*max(p['predictedSuccessfulTime_s'],0.),p['candidateId'])
    elif policy=='time-only': key=lambda p:(-max(p['predictedSuccessfulTime_s'],0.),p['candidateId'])
    else: raise ValueError('unknown selector')
    return min(rows,key=key)

def evaluate_selection(predictions,labels,policy):
    if [p['candidateId'] for p in predictions]!=[y['candidateId'] for y in labels]: raise ValueError('candidate order mismatch')
    tasks=defaultdict(list)
    for p,y in zip(predictions,labels): tasks[p['resourceTaskId']].append((p,y))
    details=[]
    for task,rows in sorted(tasks.items()):
        if len(rows)<2 or any(not y['classificationMask'] for p,y in rows): continue
        successful=[y['successfulEffectiveMotionTime_s'] for p,y in rows if y['timeRegressionMask']]
        if not successful: continue
        selected=choose([p for p,y in rows],policy); truth=next(y for p,y in rows if p['candidateId']==selected['candidateId'])
        utility=truth['successfulEffectiveMotionTime_s'] if truth['timeRegressionMask'] else 0.
        details.append(dict(resourceTaskId=task,selected=selected['candidateId'],status=truth['status'],utility_s=utility,regret_s=max(successful)-utility))
    return dict(policy=policy,tasks=len(details),selectedSuccesses=sum(d['status']=='success' for d in details),
        meanUtility_s=sum(d['utility_s'] for d in details)/len(details) if details else None,
        meanRegret_s=sum(d['regret_s'] for d in details)/len(details) if details else None,details=details)
