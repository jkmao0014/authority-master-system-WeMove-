"""P3 developer training: frozen protocol, train/validation only, no warm start."""
import argparse, copy, json, math, time
from pathlib import Path
import torch
from torch import nn
from prepare_ideal_length_graph_v2 import LengthDataset, make_loader, masked_loss, verify
from ideal_motion_graph_v1 import IdealMotionGNN, collate, read_json, write_json, write_jsonl, sha256_file, set_seed

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'ml/data/phase6-ideal-length-graph/v2'
OUT=ROOT/'ml/data/phase6-ideal-length-gnn/v2'
DEPENDENCIES=['ml/train_ideal_length_v2.py','ml/prepare_ideal_length_graph_v2.py','ml/ideal_motion_graph_v1.py','ml/train_ideal_prefix_feasibility.py','ml/train_ideal_prefix_gnn.py']

def protocol():
    return {'version':'ideal-completion-length-developer-v2','dataManifestSha256':sha256_file(DATA/'manifest.json'),
        'codeHashes':{f:sha256_file(ROOT/f) for f in DEPENDENCIES},'models':['gnn','mlp'],'seeds':[20261006,20261007,20261008],
        'representativeSeed':20261006,'maxEpochs':60,'patience':10,'batchSize':32,'learningRate':0.01,'weightDecay':0.0001,'clipGradient':1,'optimizer':'plain-SGD-decoupled-weight-decay-no-momentum',
        'loss':'masked BCE completion + mean MSE normalized total/remaining length','checkpointSelection':'minimum validation joint loss; earlier epoch wins ties',
        'architectureSelection':'minimum mean validation joint loss across three seeds; gnn wins exact ties','threshold':0.5,
        'normalization':'qualified exact train labels only','initialization':'random-from-scratch','testLabelsUsed':False,'formalTrainingEligible':False,
        'scope':'developer validation; not independent test or search evaluation'}

class LengthModel(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.network=IdealMotionGNN(21,4,13,hidden=32,layers=2) if kind=='gnn' else nn.Sequential(nn.Linear(55,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,batch):
        if self.kind=='gnn':return self.network(batch)
        means=torch.stack([batch.nodes[batch.node_batch==i].mean(0) for i in range(len(batch.records))])
        last=torch.stack([batch.nodes[batch.node_batch==i][-1] for i in range(len(batch.records))])
        return self.network(torch.cat([means,last,batch.global_features],dim=1))

def evaluate(model,rows,norm):
    model.eval()
    with torch.no_grad():
        output=torch.cat([model(collate(rows[i:i+128])) for i in range(0,len(rows),128)])
        loss=float(masked_loss(output,rows))
    if not torch.isfinite(output).all():raise ValueError('nonfinite-prediction')
    probabilities=torch.sigmoid(output[:,0]).tolist();truth=[r['rawLabels']['completion'] for r in rows]
    tp=sum(y==1 and p>=.5 for y,p in zip(truth,probabilities));tn=sum(y==0 and p<.5 for y,p in zip(truth,probabilities))
    positives=sum(y==1 for y in truth);negatives=sum(y==0 for y in truth)
    metrics={'samples':len(rows),'jointLoss':loss,'accuracy':(tp+tn)/len(rows),'balancedAccuracy':(tp/positives+tn/negatives)/2 if positives and negatives else None,'confusionMatrix':[[tn,negatives-tn],[positives-tp,tp]]}
    predictions=[]
    for i,r in enumerate(rows):
        pred={k:float(output[i,j+1])*norm[k]['std']+norm[k]['mean'] for j,k in enumerate(['totalLength','remainingLength'])}
        predictions.append({'sampleId':r['sampleId'],'taskId':r['taskId'],'split':r['split'],'completionProbability':probabilities[i],**pred,'rawLabels':r['rawLabels'],'lossMasks':r['lossMasks'],'historicalShapeOverlap':r['historicalShapeOverlap']})
    for k in ['totalLength','remainingLength']:
        errors=[p[k]-r['rawLabels'][k] for p,r in zip(predictions,rows) if r['lossMasks']['length']]
        metrics[k]={'samples':len(errors),'MAE':sum(abs(e) for e in errors)/len(errors),'RMSE':math.sqrt(sum(e*e for e in errors)/len(errors))}
    return metrics,predictions

def main():
    args=argparse.ArgumentParser();args.add_argument('--register',action='store_true');args=args.parse_args()
    verify(DATA);p=protocol()
    if args.register:
        if (OUT/'preregistration.json').exists():raise ValueError('preregistration-exists')
        OUT.mkdir(parents=True,exist_ok=True);write_json(OUT/'preregistration.json',p)
        print('registered training protocol; no model trained');return
    if not (OUT/'preregistration.json').exists():raise ValueError('register-before-training')
    if read_json(OUT/'preregistration.json')!=p:raise ValueError('protocol-or-input-hash-mismatch')
    if (OUT/'run-started.json').exists():raise ValueError('run-already-started-use-new-version')
    training=LengthDataset(DATA,'train').rows;validation=LengthDataset(DATA,'validation').rows;norm=read_json(DATA/'normalization.json')
    if len(training)!=441 or len(validation)!=186:raise ValueError('unexpected-qualified-counts')
    write_json(OUT/'run-started.json',{'startedUnix':time.time(),'protocolSha256':sha256_file(OUT/'preregistration.json'),'testOpened':False})
    runs=[]
    for kind in p['models']:
        for seed in p['seeds']:
            set_seed(seed);model=LengthModel(kind)
            loader=make_loader(DATA,'train',p['batchSize'],seed,True);best=None;waiting=0;history=[]
            for epoch in range(1,p['maxEpochs']+1):
                model.train()
                for batch in loader:
                    model.zero_grad();loss=masked_loss(model(batch),batch.records)
                    if not torch.isfinite(loss):raise ValueError('nonfinite-training-loss')
                    loss.backward()
                    if any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('nonfinite-gradient')
                    torch.nn.utils.clip_grad_norm_(model.parameters(),p['clipGradient'])
                    with torch.no_grad():
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.mul_(1-p['learningRate']*p['weightDecay']);parameter.add_(parameter.grad,alpha=-p['learningRate'])
                val,_=evaluate(model,validation,norm);history.append({'epoch':epoch,'validation':val})
                if best is None or val['jointLoss']<best['validation']['jointLoss']:
                    best={'epoch':epoch,'validation':val,'weights':copy.deepcopy(model.state_dict())};waiting=0
                else:waiting+=1
                if waiting>=p['patience']:break
            model.load_state_dict(best['weights']);metrics,predictions=evaluate(model,validation,norm)
            checkpoint=f'{kind}-{seed}.pt';torch.save({'state_dict':best['weights'],'kind':kind,'seed':seed,'epoch':best['epoch'],'dataManifestSha256':p['dataManifestSha256']},OUT/checkpoint)
            write_jsonl(OUT/f'{kind}-{seed}-validation.jsonl',predictions);write_json(OUT/f'{kind}-{seed}-history.json',history)
            run={'kind':kind,'seed':seed,'bestEpoch':best['epoch'],'epochsRun':len(history),'parameters':sum(v.numel() for v in model.parameters()),'checkpoint':checkpoint,'checkpointSha256':sha256_file(OUT/checkpoint),'validation':metrics};runs.append(run)
            write_json(OUT/'progress.json',{'completedRuns':runs,'expectedRuns':6,'testOpened':False});print(json.dumps(run),flush=True)
    scores={k:sum(r['validation']['jointLoss'] for r in runs if r['kind']==k)/3 for k in p['models']}
    selected=min(p['models'],key=lambda k:(scores[k],p['models'].index(k)));frozen=next(r for r in runs if r['kind']==selected and r['seed']==p['representativeSeed'])
    # A train-derived constant predictor is a transparent regression reference, not a fitted validation baseline.
    base={k:sum(abs(r['rawLabels'][k]-norm[k]['mean']) for r in validation if r['lossMasks']['length'])/sum(r['lossMasks']['length'] for r in validation) for k in ['totalLength','remainingLength']}
    report={'runs':runs,'meanValidationJointLoss':scores,'selectedArchitecture':selected,'frozenRepresentative':frozen,'trainMeanBaselineMAE':base,'train':len(training),'validation':len(validation),'testEvaluated':0,'formalTrainingEligible':False,'limitations':['developer-validation-only','historical-shape-overlap','13-of-54-development-tasks','no-search-benefit-demonstrated']}
    write_json(OUT/'training-report.json',report);write_json(OUT/'frozen-model.json',{'selectionRule':p['architectureSelection'],'representativeSeedFixedBeforeTraining':True,**frozen,'testOpened':False})
    write_json(OUT/'manifest.json',{'files':{f.name:sha256_file(f) for f in OUT.iterdir() if f.is_file()}})
    print(json.dumps({'selectedArchitecture':selected,'meanValidationJointLoss':scores,'representativeEpoch':frozen['bestEpoch'],'testEvaluated':0},indent=2))

if __name__=='__main__':main()
