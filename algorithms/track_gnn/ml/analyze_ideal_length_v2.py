"""Read-only frozen-checkpoint diagnosis. No training or test data access."""
import json, math
from pathlib import Path
import torch
from train_ideal_length_v2 import OUT as MODELS, DATA, LengthModel,evaluate
from prepare_ideal_length_graph_v2 import LengthDataset,verify
from ideal_motion_graph_v1 import read_json,read_jsonl,write_json,write_jsonl,sha256_file,collate,set_seed

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ml/data/phase6-ideal-length-analysis/v2'

def auc(truth,probability):
    positive=[p for y,p in zip(truth,probability) if y==1];negative=[p for y,p in zip(truth,probability) if y==0]
    if not positive or not negative:return None
    return sum(1 if a>b else .5 if a==b else 0 for a in positive for b in negative)/(len(positive)*len(negative))

def mean_ranks(values):
    indexes=sorted(range(len(values)),key=lambda i:values[i]);ranks=[0.]*len(values);i=0
    while i<len(indexes):
        j=i+1
        while j<len(indexes) and values[indexes[j]]==values[indexes[i]]:j+=1
        for k in range(i,j):ranks[indexes[k]]=(i+1+j)/2
        i=j
    return ranks

def correlation(a,b):
    if len(a)<2:return None
    am=sum(a)/len(a);bm=sum(b)/len(b);den=math.sqrt(sum((x-am)**2 for x in a)*sum((y-bm)**2 for y in b))
    return sum((x-am)*(y-bm) for x,y in zip(a,b))/den if den else None

def classification(rows):
    ys=[r['rawLabels']['completion'] for r in rows];ps=[r['completionProbability'] for r in rows]
    tp=sum(y==1 and p>=.5 for y,p in zip(ys,ps));tn=sum(y==0 and p<.5 for y,p in zip(ys,ps));pos=sum(y==1 for y in ys);neg=sum(y==0 for y in ys)
    return {'samples':len(rows),'positive':pos,'negative':neg,'predictedPositive':sum(p>=.5 for p in ps),'accuracy':(tp+tn)/len(rows),'balancedAccuracy':(tp/pos+tn/neg)/2 if pos and neg else None,'ROC_AUC':auc(ys,ps),'BCE':sum(-y*math.log(max(p,1e-7))-(1-y)*math.log(max(1-p,1e-7)) for y,p in zip(ys,ps))/len(rows),'probabilityByTruth':{str(y):{'min':min(v),'mean':sum(v)/len(v),'max':max(v)} for y in [0,1] if (v:=[p for label,p in zip(ys,ps) if label==y])},'confusionMatrix':[[tn,neg-tn],[pos-tp,tp]]}

def ranking(rows):
    groups={}
    for r in rows:
        if r['lossMasks']['length']:groups.setdefault(r['taskId'],[]).append(r)
    results=[]
    for task,group in groups.items():
        # Metric-only 1e-9-cell equivalence avoids treating roundoff as ranking signal.
        actual=[round(r['rawLabels']['totalLength'],9) for r in group];predicted=[r['totalLength'] for r in group]
        top=sorted(group,key=lambda r:(-r['totalLength'],r['sampleId']))[0]
        regret=max(actual)-round(top['rawLabels']['totalLength'],9)
        results.append({'taskId':task,'exactPrefixes':len(group),'distinctTruthLengths':len(set(actual)),'informativeRanking':len(set(actual))>1,'spearman':correlation(mean_ranks(actual),mean_ranks(predicted)),'bestObservedConditionalLength':max(actual),'chosenActualConditionalLength':top['rawLabels']['totalLength'],'regret':max(0,regret)})
    return results

def gradients(model,rows):
    model.eval();batch=collate(rows[:32]);output=model(batch);records=batch.records
    labels=torch.tensor([r['rawLabels']['completion'] for r in records],dtype=output.dtype)
    cm=torch.nn.functional.binary_cross_entropy_with_logits(output[:,0],labels)
    mask=torch.tensor([r['lossMasks']['length'] for r in records],dtype=torch.bool)
    target=torch.tensor([[r['normalizedLengthLabels'][k] or 0 for k in ['totalLength','remainingLength']] for r in records],dtype=output.dtype)
    lm=torch.nn.functional.mse_loss(output[mask,1:],target[mask])
    parameters=list(model.parameters());gc=torch.autograd.grad(cm,parameters,retain_graph=True,allow_unused=True);gl=torch.autograd.grad(lm,parameters,allow_unused=True)
    c=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gc,parameters)]);l=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gl,parameters)])
    return {'diagnosticBatchSize':len(records),'BCE':float(cm.detach()),'lengthMSE':float(lm.detach()),'classificationGradientNorm':float(c.norm()),'lengthGradientNorm':float(l.norm()),'gradientCosine':float(torch.dot(c,l)/(c.norm()*l.norm()).clamp_min(1e-12)),'optimizerSteps':0,'scope':'single-fixed-training-batch-not-causal-proof'}

def main():
    if (OUT/'manifest.json').exists():raise ValueError('analysis-output-exists')
    verify(DATA);verify(MODELS)
    p=read_json(MODELS/'preregistration.json')
    if sha256_file(DATA/'manifest.json')!=p['dataManifestSha256']:raise ValueError('graph-hash-mismatch')
    for file,digest in p['codeHashes'].items():
        if sha256_file(ROOT/file)!=digest:raise ValueError('code-hash-mismatch')
    norm=read_json(DATA/'normalization.json');splitRows={s:LengthDataset(DATA,s).rows for s in ['train','validation']}
    raw={r['sampleId']:r for r in read_jsonl(ROOT/'ml/data/phase6-ideal-length-expanded/v2/samples.jsonl')}
    report={'models':[],'testEvaluated':0,'weightsUpdated':False,'formalTrainingEligible':False};allErrors=[]
    for run in read_json(MODELS/'training-report.json')['runs']:
        set_seed(run['seed']);model=LengthModel(run['kind']);model.load_state_dict(torch.load(MODELS/run['checkpoint'],weights_only=True,map_location='cpu')['state_dict'])
        result={'kind':run['kind'],'seed':run['seed'],'splits':{},'trainingGradientDiagnostic':gradients(model,splitRows['train'])}
        for split,rows in splitRows.items():
            metrics,predictions=evaluate(model,rows,norm)
            if split=='validation' and abs(metrics['jointLoss']-run['validation']['jointLoss'])>1e-6:raise ValueError('checkpoint-reload-mismatch')
            groups={}
            for prediction in predictions:
                r=raw[prediction['sampleId']];prediction.update(prefixLength=len(r['nodes']),targetRouteLength=r['targetRouteLength'])
                for key,value in [('taskId',r['taskId']),('prefixLength',len(r['nodes'])),('targetRouteLength',r['targetRouteLength'])]:groups.setdefault(key,{}).setdefault(str(value),[]).append(prediction)
            ranked=ranking(predictions)
            result['splits'][split]={'metrics':metrics,'classification':classification(predictions),'ranking':ranked,'groups':{k:{v:classification(g) for v,g in values.items()} for k,values in groups.items()}}
            errors=sorted([dict(r,kind=run['kind'],seed=run['seed'],absoluteTotalLengthError=abs(r['totalLength']-r['rawLabels']['totalLength'])) for r in predictions if r['lossMasks']['length']],key=lambda r:-r['absoluteTotalLengthError'])[:10]
            falsePositive=sorted([dict(r,kind=run['kind'],seed=run['seed'],errorType='false-positive') for r in predictions if r['rawLabels']['completion']==0 and r['completionProbability']>=.5],key=lambda r:-r['completionProbability'])[:10]
            allErrors.extend(errors+falsePositive)
        report['models'].append(result);print(f"analyzed {run['kind']} {run['seed']}",flush=True)
    report['dataDistribution']={s:{'samples':len(rows),'positive':sum(r['rawLabels']['completion']==1 for r in rows),'negative':sum(r['rawLabels']['completion']==0 for r in rows),'exactLengthLabels':sum(r['lossMasks']['length'] for r in rows),'taskFamilies':len({r['taskFamilyId'] for r in rows})} for s,rows in splitRows.items()}
    report['rankingTruthEquivalenceCells']=1e-9
    report['interpretationLimits']=['gradient-diagnostic-one-training-batch-only','ranking-only-exact-prefixes-not-all-search-actions','no-claim-of-global-optimality','not-independent-test','no-threshold-selection']
    OUT.mkdir(parents=True,exist_ok=True);write_json(OUT/'analysis-report.json',report);write_jsonl(OUT/'error-cases.jsonl',allErrors)
    write_json(OUT/'manifest.json',{'modelManifestSha256':sha256_file(MODELS/'manifest.json'),'graphManifestSha256':sha256_file(DATA/'manifest.json'),'scriptSha256':sha256_file(Path(__file__)),'files':{f.name:sha256_file(f) for f in OUT.iterdir() if f.is_file()}})
    print(json.dumps({'dataDistribution':report['dataDistribution'],'testEvaluated':0},indent=2))

if __name__=='__main__':main()
