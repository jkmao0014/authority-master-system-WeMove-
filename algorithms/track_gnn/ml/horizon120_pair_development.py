"""P54-E: preregistered 2x2 spatial encoder / train-only sibling-pair ablation."""
import copy
import io
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_sequence

import horizon120_development as prior
from horizon120_observed_graph import collate, multitask_loss

ROOT = prior.ROOT
VERSION = 'horizon120-pair-development-p54e-v1'
BASELINE = ROOT / 'ml/experiments/horizon120-development/p54d-v1/e87280997cad40e2'
BASELINE_HASH = 'e87280997cad40e22b7451e09dc21d170c60f08d545ac28cddf0e2b3c547198c'
PRIOR_QA = ROOT / 'output/horizon120-training-qa/p54d-v1/2026-10-23T00-51-29-686Z'
PARENT = ROOT / 'ml/experiments/horizon120-pair-development/p54e-v1'
METHODS = ('shallow-pair', 'ordered-mse', 'ordered-pair')
SEEDS = prior.SEEDS
SPEC = dict(hidden=24, epochs=60, batchSize=8, learningRate=.001, weightDecay=0., optimizer='Adam',
    seeds=list(SEEDS), representativeSeed=SEEDS[0], classificationThreshold=.5,
    shallowArchitecture='unchanged P54C one-round entity/visit GNN',
    orderedArchitecture='three residual edge-message rounds, entity/visit mean pools and ordered-visit GRU',
    messageRounds=3, featureChanges=False, normalizationRefit=False,
    baseLoss=prior.SPEC['loss'], pairWeight=.25, pairTemperatureStandardized=.25,
    pairLoss='softplus(-sign(true difference)*predicted standardized difference/temperature) + smoothL1(predicted difference,true standardized difference)',
    pairSource='train-new only: prelabel spatial hard pairs, both real captures, absolute true time gap >= 0.5 seconds',
    minimumPairGapSeconds=.5, pairSampling='one training pool per optimizer step; shuffled complete pool cycles with separate seed+617 generator; all pairs in chosen pool',
    optimizerBatchOrder='same shuffled train graph batches and seeds as P54D',
    epochSelection=prior.SPEC['epochSelection'], ranking=prior.SPEC['ranking'],
    reusedControl='P54D gnn for the same three seeds; identical optimizer, graph batch order, 60 epochs, no pair term',
    computeParity='equal 540 optimizer steps per arm; extra pair forwards and ordered model FLOPs are NOT equal compute',
    promotionGates=dict(minMeanHardPairConcordance=.60, minHardPairImprovement=.10,
        minAllCapturedPairImprovement=.10, maximumTimeMaeRatio=1.10,
        maximumBalancedAccuracyDrop=.05, maximumRegretRatio=1.10),
    selectionAmongPassingMethods='highest mean spatial-hard-pair concordance; then lowest mean validation criterion; then method name',
    validationReuse='same development validation used in P54D; NOT independent generalization evidence',
    threads=1, device='cpu', deterministic=True, authorizedNewRuns=9, maximumNewOptimizerSteps=4860,
    hyperparameterSearch=False, testOpeningAuthorized=False, webModelReplacement=False, formalTrainingEligible=False)
CODE = ('ml/horizon120_pair_development.py', 'ml/train_horizon120_pair_development.py',
        'scripts/run-horizon120-pair-development.mjs')


class OrderedVisitGNN(nn.Module):
    """Only existing static features. Sequence order is not the tensor row order."""
    def __init__(self, registry, hidden=24):
        super().__init__()
        self.model_emb=nn.Embedding(len(registry['model']),6)
        self.mode_emb=nn.Embedding(len(registry['mode']),8)
        self.edge_emb=nn.Embedding(len(registry['edge']),4)
        self.node_in=nn.Linear(29+14,hidden)
        self.messages=nn.ModuleList(nn.Linear(hidden+17+4,hidden) for _ in range(3))
        self.updates=nn.ModuleList(nn.Linear(hidden*2,hidden) for _ in range(3))
        self.norms=nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3))
        self.visit_sequence=nn.GRU(hidden,hidden,batch_first=True)
        self.graph=nn.Sequential(nn.Linear(hidden*3+136,hidden*2),nn.ReLU(),nn.Linear(hidden*2,hidden),nn.ReLU())
        self.regression=nn.Linear(hidden,4); self.capture=nn.Linear(hidden,1)
        self.failure=nn.Linear(hidden,len(registry['failure']))

    def forward(self,b):
        h=F.relu(self.node_in(torch.cat((b['x'],self.model_emb(b['model']),self.mode_emb(b['mode'])),dim=1)))
        src,dst=b['edgeIndex']; edge=torch.cat((b['edgeAttr'],self.edge_emb(b['edgeType'])),dim=1)
        degree=torch.zeros(h.shape[0],dtype=h.dtype).index_add(0,dst,torch.ones_like(dst,dtype=h.dtype)).clamp_min(1).unsqueeze(1)
        for message,update,norm in zip(self.messages,self.updates,self.norms,strict=True):
            msg=F.relu(message(torch.cat((h[src],edge),dim=1)))
            aggregate=torch.zeros_like(h).index_add(0,dst,msg)/degree
            h=norm(h+F.relu(update(torch.cat((h,aggregate),dim=1))))
        pools=[]; graph_count=len(b['candidateId'])
        for kind in (0,1):
            mask=b['xRawKind'][:,kind]
            total=torch.zeros(graph_count,h.shape[1],dtype=h.dtype).index_add(0,b['graphIndex'],h*mask[:,None])
            count=torch.zeros(graph_count,dtype=h.dtype).index_add(0,b['graphIndex'],mask).clamp_min(1)
            pools.append(total/count[:,None])
        sequences=[]
        for graph_index in range(graph_count):
            indices=((b['graphIndex']==graph_index)&(b['xRawKind'][:,1]==1)).nonzero().flatten()
            if not len(indices): raise ValueError('ordered encoder requires visits')
            # Feature21 is sequenceIndex; frozen normalization has positive scale.
            order=b['x'][indices,21].argsort()
            sequences.append(h[indices[order]])
        _,last=self.visit_sequence(pack_sequence(sequences,enforce_sorted=False))
        representation=self.graph(torch.cat((*pools,last[-1],b['globalAttr']),dim=1))
        return dict(regression=self.regression(representation),capture=self.capture(representation).squeeze(1),failure=self.failure(representation))


def build_model(method,registry):
    if method=='shallow-pair': return prior.build_model('gnn',registry,SPEC['hidden'])
    if method in ('ordered-mse','ordered-pair'): return OrderedVisitGNN(registry,SPEC['hidden']).cpu()
    raise ValueError('unregistered P54E method')


def training_pairs(dataset,proofs):
    if dataset.role!='train-new' or len(dataset)!=72:
        raise ValueError('pair labels must come from the fixed 72 training routes only')
    graphs={g['candidateId']:g for g in dataset.graphs}
    if len(graphs)!=72 or set(graphs)!=set(dataset.normalizer['candidateIds']):
        raise ValueError('pair training identities')
    pools=defaultdict(list); sigma=dataset.normalizer['regression'][0]['std'][0]
    for a,b in sorted(proofs):
        if a not in graphs or b not in graphs: continue
        x,y=graphs[a],graphs[b]
        if x['reservedRole']!='train-new' or y['reservedRole']!='train-new': raise ValueError('pair role')
        if x['poolId']!=y['poolId'] or x['globalRaw']!=y['globalRaw']: raise ValueError('spatial pair parity')
        if not x['labels']['regressionLossMask'][0] or not y['labels']['regressionLossMask'][0]: continue
        if x['labels']['classificationRaw'][0]!=1 or y['labels']['classificationRaw'][0]!=1:
            raise ValueError('successful time pairs require actual captures')
        gap=x['labels']['regressionRaw'][0]-y['labels']['regressionRaw'][0]
        if abs(gap)<SPEC['minimumPairGapSeconds']: continue
        pools[x['poolId']].append(dict(candidateIds=[a,b],trueGapSeconds=gap,standardizedGap=gap/sigma,
            poolId=x['poolId'],sourceRole='train-new',formalTrainingEligible=False))
    if not pools: raise ValueError('no observed training spatial pairs')
    return dict(sorted(pools.items()))


class PairPoolSampler:
    def __init__(self,pools,seed):
        self.names=sorted(pools); self.generator=torch.Generator().manual_seed(seed+617)
        self.order=[]; self.cursor=0

    def next(self):
        if self.cursor==len(self.order):
            self.order=torch.randperm(len(self.names),generator=self.generator).tolist(); self.cursor=0
        result=self.names[self.order[self.cursor]]; self.cursor+=1; return result


def make_pair_batch(dataset,pairs):
    if dataset.role!='train-new' or any(p['sourceRole']!='train-new' for p in pairs):
        raise ValueError('pair batch role')
    by_id={g['candidateId']:g for g in dataset.graphs}
    ids=sorted({cid for p in pairs for cid in p['candidateIds']}); index={cid:i for i,cid in enumerate(ids)}
    batch=collate([by_id[cid] for cid in ids])
    endpoints=torch.tensor([[index[cid] for cid in p['candidateIds']] for p in pairs],dtype=torch.long)
    target=torch.tensor([p['standardizedGap'] for p in pairs],dtype=torch.float32)
    return batch,endpoints,target


def pair_loss(output,batch,endpoints,target):
    if set(batch['reservedRole'])!={'train-new'}: raise ValueError('validation/test pair optimization forbidden')
    if endpoints.ndim!=2 or endpoints.shape[1]!=2 or target.shape!=(len(endpoints),) or not len(endpoints):
        raise ValueError('pair dimensions')
    if not torch.isfinite(target).all() or (target==0).any(): raise ValueError('nonfinite or tied pair target')
    a,b=endpoints.T
    if (a==b).any() or not batch['regressionLossMask'][endpoints,0].all() or not (batch['classification'][endpoints,0]==1).all():
        raise ValueError('pair labels unavailable or noncaptured')
    for i,j in endpoints.tolist():
        if batch['poolId'][i]!=batch['poolId'][j] or not torch.equal(batch['globalAttr'][i],batch['globalAttr'][j]):
            raise ValueError('pair must have same inventory and identical global features')
    expected=batch['regression'][a,0]-batch['regression'][b,0]
    if not torch.allclose(expected,target,atol=2e-6,rtol=1e-6): raise ValueError('pair target differs from unchanged train labels')
    difference=output['regression'][a,0]-output['regression'][b,0]
    value=(F.softplus(-target.sign()*difference/SPEC['pairTemperatureStandardized'])+
           F.smooth_l1_loss(difference,target,reduction='none')).mean()
    if not torch.isfinite(value): raise ValueError('nonfinite pair loss')
    return value


def load_data():
    directory,context_hash,data=prior.load_plan(BASELINE)
    if context_hash!=BASELINE_HASH: raise ValueError('baseline protocol changed')
    qa=prior.read(PRIOR_QA/'verification-report.json')
    for f,h in prior.read(PRIOR_QA/'output-manifest.json')['files'].items():
        if prior.file_sha(PRIOR_QA/f)!=h: raise ValueError('P54D QA artifact changed')
    if not qa['allEngineeringChecksPassed'] or qa['totalChecks']!=1940 or qa['testOpened']:
        raise ValueError('P54D engineering prerequisite')
    for f,h in qa['sourceHashes'].items():
        if prior.file_sha(ROOT/f)!=h: raise ValueError('P54D QA implementation changed')
    for f,h in prior.read(BASELINE/'output-manifest.json')['files'].items():
        if prior.file_sha(BASELINE/f)!=h: raise ValueError('baseline files changed')
    data['pools']=training_pairs(data['train-new'],data['proofs'])
    data['controlReports']=[prior.verify_run(directory/f'gnn-{s}',context_hash,data) for s in SEEDS]
    return data


def run_ids(): return [f'{method}-{seed}' for seed in SEEDS for method in METHODS]


def prepare():
    prior.configure(); data=load_data()
    protocol=dict(version=VERSION,specification=SPEC,runtime=prior.runtime(),baselineProtocolSHA256=BASELINE_HASH,
        graphContextHash=prior.GRAPH_HASH,inputHashes=prior.input_hashes(),
        baselineManifestSHA256=prior.file_sha(BASELINE/'output-manifest.json'),priorQaManifestSHA256=prior.file_sha(PRIOR_QA/'output-manifest.json'),
        codeHashes={f:prior.file_sha(ROOT/f) for f in CODE},
        pairPools=data['pools'],pairCount=sum(map(len,data['pools'].values())),pairPoolCount=len(data['pools']),
        runOrder=run_ids(),reusedControls=[f'gnn-{s}' for s in SEEDS],
        trainCandidateIds=[g['candidateId'] for g in data['train-new'].graphs],
        validationCandidateIds=[g['candidateId'] for g in data['validation-new'].graphs],
        counts=dict(train=72,validation=36,testSealed=36),testLabelsRead=False,newRapierRuns=0,formalTrainingEligible=False)
    context_hash=prior.digest(prior.text(protocol).encode('utf8')); directory=PARENT/context_hash[:16]
    auth_path=directory/'authorization.json'
    frozen=prior.read(auth_path)['frozenAtUtc'] if auth_path.exists() else datetime.now(timezone.utc).isoformat()
    contents={'protocol.json':prior.text(protocol),'authorization.json':prior.text(dict(protocolSHA256=context_hash,
        frozenAtUtc=frozen,authorizedNewRuns=run_ids(),maximumOptimizerSteps=4860,
        testOpeningAuthorized=False,formalTrainingEligible=False))}
    for f,c in contents.items(): prior.immutable(directory/f,c)
    prior.immutable(directory/'plan-manifest.json',prior.text(dict(protocolSHA256=context_hash,
        files={f:prior.digest(c.encode('utf8')) for f,c in contents.items()})))
    return dict(output=str(directory.relative_to(ROOT)).replace('\\','/'),protocolSHA256=context_hash,
        trainingPairCount=protocol['pairCount'],trainingPairPools=protocol['pairPoolCount'],optimizerStepsThisInvocation=0,testOpened=False)


def load_plan(directory):
    directory=Path(directory).resolve()
    if directory.parent!=PARENT.resolve(): raise ValueError('P54E output scope')
    manifest=prior.read(directory/'plan-manifest.json'); protocol=prior.read(directory/'protocol.json')
    context_hash=manifest['protocolSHA256']
    if prior.file_sha(directory/'protocol.json')!=context_hash or directory.name!=context_hash[:16]: raise ValueError('P54E protocol hash')
    for f,h in manifest['files'].items():
        if prior.file_sha(directory/f)!=h: raise ValueError('P54E immutable plan changed')
    if protocol['version']!=VERSION or protocol['specification']!=SPEC or protocol['runtime']!=prior.runtime() or protocol['runOrder']!=run_ids():
        raise ValueError('P54E frozen specification changed')
    for f,h in protocol['codeHashes'].items():
        if prior.file_sha(ROOT/f)!=h: raise ValueError('P54E frozen code changed')
    if protocol['inputHashes']!=prior.input_hashes() or protocol['baselineManifestSHA256']!=prior.file_sha(BASELINE/'output-manifest.json') or protocol['priorQaManifestSHA256']!=prior.file_sha(PRIOR_QA/'output-manifest.json'):
        raise ValueError('P54E frozen inputs changed')
    authorization=prior.read(directory/'authorization.json')
    if authorization['protocolSHA256']!=context_hash or authorization['authorizedNewRuns']!=run_ids() or authorization['testOpeningAuthorized']:
        raise ValueError('P54E authorization changed')
    data=load_data()
    if protocol['pairPools']!=data['pools']: raise ValueError('P54E train-only pair reconstruction changed')
    return directory,context_hash,data


def train_one(data,method,seed,*,epochs=None):
    prior.configure(); torch.manual_seed(seed); train=data['train-new']; model=build_model(method,train.registry)
    initial=prior.state_hash(model.state_dict()); optimizer=torch.optim.Adam(model.parameters(),lr=SPEC['learningRate'],weight_decay=SPEC['weightDecay'])
    loader=prior.make_loader(train,batch_size=SPEC['batchSize'],seed=seed); sampler=PairPoolSampler(data['pools'],seed)
    pair_batches={name:make_pair_batch(train,pairs) for name,pairs in data['pools'].items()}
    best_score=float('inf'); best=None; history=[]; steps=0; pool_exposures=defaultdict(int)
    with_pairs=method.endswith('-pair')
    for epoch in range(1,(epochs if epochs is not None else SPEC['epochs'])+1):
        model.train(); losses=[]; pair_losses=[]
        for batch in loader:
            if set(batch['reservedRole'])!={'train-new'}: raise ValueError('training role violation')
            optimizer.zero_grad(set_to_none=True); base_loss,_=multitask_loss(model(batch),batch)
            if with_pairs:
                pool=sampler.next(); paired,endpoints,target=pair_batches[pool]
                ranking=pair_loss(model(paired),paired,endpoints,target); pool_exposures[pool]+=1
                loss=base_loss+SPEC['pairWeight']*ranking
                pair_losses.append(float(ranking.detach()))
            else: loss=base_loss
            if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
            optimizer.step(); steps+=1; losses.append(float(loss.detach()))
        predicted=prior.predictions(model,data['validation-new']); score=prior.selection_criterion(predicted,data['validation-new'].graphs)
        history.append(dict(epoch=epoch,trainMeanBatchLoss=sum(losses)/len(losses),
            trainMeanPairLoss=sum(pair_losses)/len(pair_losses) if pair_losses else None,validation=score))
        if score['value']<best_score:
            best_score=score['value']; best=copy.deepcopy(model.state_dict()); best_epoch=epoch
    model.load_state_dict(best)
    if prior.state_hash(best)==initial: raise ValueError('weights unchanged after optimization')
    tr=prior.predictions(model,train); va=prior.predictions(model,data['validation-new'])
    report=dict(method=method,seed=seed,bestEpoch=best_epoch,epochs=len(history),optimizerSteps=steps,
        initialTensorStateSHA256=initial,selectedTensorStateSHA256=prior.state_hash(best),weightsChanged=True,
        parameters=sum(p.numel() for p in model.parameters()),pairLossEnabled=with_pairs,
        pairPoolExposures=dict(sorted(pool_exposures.items())),trainPairCount=sum(map(len,data['pools'].values())),
        train=prior.evaluate(tr,train,data['proofs']),validation=prior.evaluate(va,data['validation-new'],data['proofs']),
        checkpointSelection='unchanged validation capture BCE + successful-time MSE; no validation pair selection',
        gradientsFinite=True,testLabelsRead=False,formalTrainingEligible=False)
    return best,report,history,tr,va


RUN_FILES=('selected.pt','report.json','learning-curves.json','train-predictions.jsonl','validation-predictions.jsonl')


def verify_run(directory,context_hash,data):
    manifest=prior.read(directory/'run-manifest.json')
    if manifest['protocolSHA256']!=context_hash or set(manifest['files'])!=set(RUN_FILES): raise ValueError('P54E run manifest')
    for f,h in manifest['files'].items():
        if prior.file_sha(directory/f)!=h: raise ValueError('P54E run file changed')
    report=prior.read(directory/'report.json'); checkpoint=torch.load(directory/'selected.pt',map_location='cpu',weights_only=True)
    for key,value in [('protocolSHA256',context_hash),('method',report['method']),('seed',report['seed']),('epoch',report['bestEpoch'])]:
        if checkpoint[key]!=value: raise ValueError('P54E checkpoint metadata')
    history=prior.read(directory/'learning-curves.json'); earliest=min(history,key=lambda r:(r['validation']['value'],r['epoch']))
    if len(history)!=60 or report['epochs']!=60 or report['optimizerSteps']!=540 or report['bestEpoch']!=earliest['epoch']:
        raise ValueError('P54E budget or epoch selection')
    if prior.state_hash(checkpoint['stateDict'])!=report['selectedTensorStateSHA256'] or not report['weightsChanged']:
        raise ValueError('P54E selected weights')
    enabled=report['method'].endswith('-pair')
    if report['pairLossEnabled']!=enabled or (sum(report['pairPoolExposures'].values())!=540 if enabled else bool(report['pairPoolExposures'])):
        raise ValueError('P54E pair exposure count')
    if enabled and max(report['pairPoolExposures'].values())-min(report['pairPoolExposures'].values())>1:
        raise ValueError('P54E unbalanced pool sampling')
    model=build_model(report['method'],data['train-new'].registry); model.load_state_dict(checkpoint['stateDict'])
    for role,name in [('train-new','train'),('validation-new','validation')]:
        p=prior.predictions(model,data[role])
        if (directory/(name+'-predictions.jsonl')).read_text(encoding='utf8')!=''.join(prior.text(row) for row in p):
            raise ValueError('P54E predictions not reproducible')
        if prior.evaluate(p,data[role],data['proofs'])!=report[name]: raise ValueError('P54E metrics not reproducible')
    return report


def means(reports):
    getters=dict(captureAccuracy=lambda r:r['capture']['Accuracy'],balancedAccuracy=lambda r:r['capture']['BalancedAccuracy'],
        timeMAE=lambda r:r['successfulEffectiveMotionTime']['MAE'],criterion=lambda r:r['selectionCriterion']['value'],
        hardPairConcordance=lambda r:r['routeSelection']['spatialHardPairs']['concordance'],
        allCapturedPairConcordance=lambda r:r['routeSelection']['sameInventoryCapturedPairs']['concordance'],
        top1CaptureRate=lambda r:r['routeSelection']['top1CaptureRate'],regretSeconds=lambda r:r['routeSelection']['meanRegretSeconds'])
    result={}
    for name,getter in getters.items():
        values=[getter(r['validation']) for r in reports]; average=sum(values)/len(values)
        result[name]=dict(mean=average,populationStd=math.sqrt(sum((v-average)**2 for v in values)/len(values)),values=values)
    return result


def promotion_checks(candidate,control):
    c={k:v['mean'] for k,v in candidate.items()}; b={k:v['mean'] for k,v in control.items()}; g=SPEC['promotionGates']
    return dict(hardPairAboveAbsoluteGate=c['hardPairConcordance']>=g['minMeanHardPairConcordance'],
        hardPairImproved=c['hardPairConcordance']>=b['hardPairConcordance']+g['minHardPairImprovement'],
        allCapturedPairsImproved=c['allCapturedPairConcordance']>=b['allCapturedPairConcordance']+g['minAllCapturedPairImprovement'],
        successfulTimeMaeProtected=c['timeMAE']<=b['timeMAE']*g['maximumTimeMaeRatio'],
        balancedAccuracyProtected=c['balancedAccuracy']>=b['balancedAccuracy']-g['maximumBalancedAccuracyDrop'],
        regretProtected=c['regretSeconds']<=b['regretSeconds']*g['maximumRegretRatio']+1e-9)


def aggregate(reports,data):
    summaries={'shallow-mse-reused':means(data['controlReports'])}
    summaries.update({m:means([r for r in reports if r['method']==m]) for m in METHODS})
    gates={m:promotion_checks(summaries[m],summaries['shallow-mse-reused']) for m in METHODS}
    passing=[m for m in METHODS if all(gates[m].values())]
    chosen=min(passing,key=lambda m:(-summaries[m]['hardPairConcordance']['mean'],summaries[m]['criterion']['mean'],m)) if passing else None
    return dict(version=VERSION,comparisons=summaries,promotionChecks=gates,passingMethods=passing,
        validationDevelopmentCandidate=chosen,representativeSeed=SEEDS[0],
        representatives={r['method']:r for r in reports if r['seed']==SEEDS[0]},
        scientificClaim='development ablation only; reused validation is not independent evidence',
        noWebOrSearchPromotion=True,testOpened=False,formalTrainingEligible=False)


def train(directory,verify_only=False):
    prior.configure(); directory,context_hash,data=load_plan(directory); reports=[]; new_steps=0
    for seed in SEEDS:
        for method in METHODS:
            d=directory/f'{method}-{seed}'
            if not (d/'run-manifest.json').exists():
                if verify_only: raise ValueError('P54E completed run missing')
                state,r,history,tr,va=train_one(data,method,seed)
                buffer=io.BytesIO(); torch.save(dict(protocolSHA256=context_hash,method=method,seed=seed,epoch=r['bestEpoch'],stateDict=state),buffer)
                contents={'selected.pt':buffer.getvalue(),'report.json':prior.text(r),'learning-curves.json':prior.text(history),
                    'train-predictions.jsonl':''.join(prior.text(p) for p in tr),'validation-predictions.jsonl':''.join(prior.text(p) for p in va)}
                for f,c in contents.items(): prior.immutable(d/f,c)
                prior.immutable(d/'run-manifest.json',prior.text(dict(protocolSHA256=context_hash,
                    files={f:prior.digest(c.encode('utf8') if isinstance(c,str) else c) for f,c in contents.items()})))
                new_steps+=r['optimizerSteps']
                print(prior.text(dict(progress=f'{method}-{seed}',selectedEpoch=r['bestEpoch'],optimizerSteps=540)).strip(),flush=True)
            reports.append(verify_run(d,context_hash,data))
    comparison=aggregate(reports,data)
    quality=dict(version=VERSION,allEngineeringChecksPassed=True,newCompletedRuns=9,reusedControls=3,newDevelopmentOptimizerSteps=4860,
        trainGraphs=72,validationGraphs=36,testStillSealed=36,trainOnlyPairs=sum(map(len,data['pools'].values())),
        trainOnlyPairPools=len(data['pools']),validationPairOptimizerSteps=0,normalizationRefit=False,
        predictionsAndMetricsReproduced=True,gradientsFinite=True,
        performanceGatesAllPassedByAtLeastOneCandidate=bool(comparison['passingMethods']),
        readyForSearchOrWebReplacement=False,testLabelDecryptions=0,newRapierRuns=0,formalTrainingEligible=False)
    for f,c in [('comparison.json',comparison),('training-quality-report.json',quality)]: prior.immutable(directory/f,prior.text(c))
    files=['protocol.json','authorization.json','plan-manifest.json','comparison.json','training-quality-report.json']
    files += [f'{m}-{s}/{f}' for s in SEEDS for m in METHODS for f in RUN_FILES+('run-manifest.json',)]
    prior.immutable(directory/'output-manifest.json',prior.text(dict(protocolSHA256=context_hash,files={f:prior.file_sha(directory/f) for f in sorted(files)})))
    return dict(output=str(directory.relative_to(ROOT)).replace('\\','/'),newCompletedRuns=9,reusedControls=3,
        optimizerStepsThisInvocation=new_steps,totalNewDevelopmentOptimizerSteps=4860,
        passingMethods=comparison['passingMethods'],testOpened=False,formalTrainingEligible=False)
