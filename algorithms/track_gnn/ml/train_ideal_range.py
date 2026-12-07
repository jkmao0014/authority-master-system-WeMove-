"""Pre-registered developer loss ablation; range data only, test closed."""
import argparse,copy,json,time,math
from pathlib import Path
import torch
from torch import nn
from prepare_ideal_range_graph import OUTPUT as DATA
from prepare_ideal_length_graph_v2 import LengthDataset,make_loader,verify
from ideal_motion_graph_v1 import IdealMotionGNN,collate,read_json,write_json,write_jsonl,sha256_file,set_seed
from analyze_ideal_length_v2 import classification,ranking

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'ml/data/phase6-ideal-range-gnn/v1'
VARIANTS=['gnn-single-balanced','gnn-multi-unweighted','gnn-multi-balanced','mlp-multi-balanced']

def protocol():
    return {'version':'ideal-range-loss-ablation-v1','dataManifestSha256':sha256_file(DATA/'manifest.json'),
        'codeHashes':{f:sha256_file(ROOT/f) for f in ['ml/train_ideal_range.py','ml/prepare_ideal_range_graph.py','ml/prepare_ideal_length_graph_v2.py','ml/ideal_motion_graph_v1.py','ml/analyze_ideal_length_v2.py']},
        'variants':VARIANTS,'seeds':[20261010,20261011,20261012],'representativeSeed':20261010,'epochs':80,'patience':12,'batchSize':32,
        'learningRate':.01,'weightDecay':.0001,'clipGradient':1,'optimizer':'plain-SGD-no-momentum-decoupled-weight-decay','regressionWeight':.25,
        'classWeights':'train count/(2*class count)','checkpointSelection':'minimum variant validation loss; earliest epoch wins ties',
        'candidateSelection':'multi-task variants: descending three-seed mean balanced accuracy then ascending mean total-length MAE then variant order',
        'diagnosticGate':{'meanBalancedAccuracy':.6,'meanNegativeRecall':.2},'threshold':.5,'initialization':'random-from-scratch','testOpened':False,'formalTrainingEligible':False}

class RangeModel(nn.Module):
    def __init__(self,variant):
        super().__init__();self.variant=variant
        self.network=IdealMotionGNN(21,4,16,hidden=32,layers=2) if variant.startswith('gnn') else nn.Sequential(nn.Linear(58,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,batch):
        if self.variant.startswith('gnn'):return self.network(batch)
        means=torch.stack([batch.nodes[batch.node_batch==i].mean(0) for i in range(len(batch.records))]);last=torch.stack([batch.nodes[batch.node_batch==i][-1] for i in range(len(batch.records))])
        return self.network(torch.cat([means,last,batch.global_features],1))

def range_loss(output,rows,variant,class_weights):
    cm=torch.tensor([r['lossMasks']['completion'] for r in rows],dtype=torch.bool);lm=torch.tensor([r['lossMasks']['length'] for r in rows],dtype=torch.bool)
    loss=output.sum()*0
    if cm.any():
        truth=torch.tensor([r['rawLabels']['completion'] or 0 for r in rows],dtype=output.dtype)
        bce=nn.functional.binary_cross_entropy_with_logits(output[cm,0],truth[cm],reduction='none')
        weights=torch.where(truth[cm]==1,class_weights[1],class_weights[0]) if not variant.endswith('unweighted') else torch.ones_like(bce)
        loss=loss+(bce*weights).mean()
    if 'multi' in variant and lm.any():
        targets=torch.tensor([[r['normalizedLengthLabels'][k] or 0 for k in ['totalLength','remainingLength']] for r in rows],dtype=output.dtype)
        loss=loss+.25*nn.functional.mse_loss(output[lm,1:],targets[lm])
    return loss

def evaluate(model,rows,norm,weights):
    model.eval()
    with torch.no_grad():output=torch.cat([model(collate(rows[i:i+128])) for i in range(0,len(rows),128)]);loss=float(range_loss(output,rows,model.variant,weights))
    if not torch.isfinite(output).all():raise ValueError('nonfinite-prediction')
    multi='multi' in model.variant;predictions=[]
    for i,r in enumerate(rows):
        prediction={'sampleId':r['sampleId'],'taskId':r['taskId'],'split':r['split'],'completionProbability':float(torch.sigmoid(output[i,0])),'rawLabels':r['rawLabels'],'lossMasks':r['lossMasks'],'historicalShapeOverlap':r['historicalShapeOverlap']}
        for j,k in enumerate(['totalLength','remainingLength']):prediction[k]=float(output[i,j+1])*norm[k]['std']+norm[k]['mean'] if multi else None
        predictions.append(prediction)
    metrics={'loss':loss,'classification':classification(predictions),'regressionTrained':multi}
    for k in ['totalLength','remainingLength']:
        errors=[p[k]-r['rawLabels'][k] for p,r in zip(predictions,rows) if r['lossMasks']['length']] if multi else []
        metrics[k]={'samples':len(errors),'MAE':sum(abs(e) for e in errors)/len(errors),'RMSE':math.sqrt(sum(e*e for e in errors)/len(errors))} if errors else None
    metrics['ranking']=ranking(predictions) if multi else None
    return metrics,predictions

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');args=parser.parse_args();verify(DATA);p=protocol()
    if args.register:
        if (OUT/'preregistration.json').exists():raise ValueError('protocol-exists')
        OUT.mkdir(parents=True,exist_ok=True);write_json(OUT/'preregistration.json',p);print('registered 12 runs; no training');return
    if read_json(OUT/'preregistration.json')!=p:raise ValueError('protocol-hash-mismatch')
    if (OUT/'run-started.json').exists():raise ValueError('run-already-started')
    training=LengthDataset(DATA,'train').rows;validation=LengthDataset(DATA,'validation').rows;norm=read_json(DATA/'normalization.json')
    if len(training)!=198 or len(validation)!=198:raise ValueError('qualified-count-mismatch')
    counts={y:sum(r['lossMasks']['completion'] and r['rawLabels']['completion']==y for r in training) for y in [0,1]}
    if not all(counts.values()):raise ValueError('missing-train-class')
    weights={y:sum(counts.values())/(2*n) for y,n in counts.items()}
    write_json(OUT/'class-weights.json',{'fitSplit':'train','counts':counts,'weights':weights,'sampleIds':[r['sampleId'] for r in training if r['lossMasks']['completion']]})
    write_json(OUT/'run-started.json',{'time':time.time(),'protocolSha256':sha256_file(OUT/'preregistration.json'),'testOpened':False})
    runs=[]
    for variant in VARIANTS:
        for seed in p['seeds']:
            set_seed(seed);model=RangeModel(variant);loader=make_loader(DATA,'train',p['batchSize'],seed,True);best=None;wait=0;history=[]
            for epoch in range(1,p['epochs']+1):
                model.train()
                for batch in loader:
                    model.zero_grad();loss=range_loss(model(batch),batch.records,variant,weights)
                    if not torch.isfinite(loss):raise ValueError('nonfinite-loss')
                    loss.backward()
                    if any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('nonfinite-gradient')
                    nn.utils.clip_grad_norm_(model.parameters(),p['clipGradient'])
                    with torch.no_grad():
                        for v in model.parameters():
                            if v.grad is not None:v.mul_(1-p['learningRate']*p['weightDecay']);v.add_(v.grad,alpha=-p['learningRate'])
                metrics,_=evaluate(model,validation,norm,weights);history.append({'epoch':epoch,'validation':metrics})
                if best is None or metrics['loss']<best['metrics']['loss']:best={'epoch':epoch,'metrics':metrics,'weights':copy.deepcopy(model.state_dict())};wait=0
                else:wait+=1
                if wait>=p['patience']:break
            model.load_state_dict(best['weights']);metrics,predictions=evaluate(model,validation,norm,weights);train_metrics,_=evaluate(model,training,norm,weights)
            checkpoint=f'{variant}-{seed}.pt';torch.save({'variant':variant,'seed':seed,'epoch':best['epoch'],'state_dict':best['weights'],'dataManifestSha256':p['dataManifestSha256']},OUT/checkpoint)
            write_jsonl(OUT/f'{variant}-{seed}-validation.jsonl',predictions);write_json(OUT/f'{variant}-{seed}-history.json',history)
            run={'variant':variant,'seed':seed,'bestEpoch':best['epoch'],'epochsRun':len(history),'parameters':sum(v.numel() for v in model.parameters()),'checkpoint':checkpoint,'checkpointSha256':sha256_file(OUT/checkpoint),'validation':metrics,'train':train_metrics};runs.append(run)
            write_json(OUT/'progress.json',{'completedRuns':runs,'expectedRuns':12,'testOpened':False});print(json.dumps({'variant':variant,'seed':seed,'epoch':best['epoch'],'BA':metrics['classification']['balancedAccuracy'],'totalMAE':metrics['totalLength']}),flush=True)
    summary={}
    for variant in VARIANTS:
        group=[r for r in runs if r['variant']==variant]
        summary[variant]={'meanBalancedAccuracy':sum(r['validation']['classification']['balancedAccuracy'] for r in group)/3,'meanNegativeRecall':sum(r['validation']['classification']['confusionMatrix'][0][0]/r['validation']['classification']['negative'] for r in group)/3,'meanTotalMAE':sum(r['validation']['totalLength']['MAE'] for r in group)/3 if 'multi' in variant else None,'meanRemainingMAE':sum(r['validation']['remainingLength']['MAE'] for r in group)/3 if 'multi' in variant else None}
    candidates=[v for v in VARIANTS if 'multi' in v];selected=min(candidates,key=lambda v:(-summary[v]['meanBalancedAccuracy'],summary[v]['meanTotalMAE'],VARIANTS.index(v)))
    representative=next(r for r in runs if r['variant']==selected and r['seed']==p['representativeSeed'])
    gate=summary[selected]['meanBalancedAccuracy']>=.6 and summary[selected]['meanNegativeRecall']>=.2
    write_json(OUT/'training-report.json',{'runs':runs,'summary':summary,'selectedVariant':selected,'diagnosticClassificationGatePassed':gate,'testEvaluated':0,'deployed':False,'formalTrainingEligible':False,'limitations':['four-development-tasks-only','historical-shape-overlap','prefix-ranking-not-search-success']})
    write_json(OUT/'frozen-model.json',{'variant':selected,'seedFixedBeforeTraining':True,'representative':representative,'diagnosticClassificationGatePassed':gate,'deployed':False,'testOpened':False})
    write_json(OUT/'manifest.json',{'files':{f.name:sha256_file(f) for f in OUT.iterdir() if f.is_file()}})
    print(json.dumps({'summary':summary,'selected':selected,'diagnosticGatePassed':gate},indent=2))

if __name__=='__main__':main()
