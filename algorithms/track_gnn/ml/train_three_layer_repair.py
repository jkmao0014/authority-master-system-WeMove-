"""Fixed single-seed six-run development ablation; external test targets never read."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import torch
from platform_training import read, write, file_sha, jsonlines
from unified_platform_training import (PlatformOrderedGNN, GlobalMLP, fit_vocabulary, fit_normalizer,
    normalize, collate, masked_loss, predictions, report_metrics, validate_targets, constants)
from platform_ordered_graph_v2 import graph_from_row as codec_v2
from platform_candidate_graph_v3 import graph_from_row as codec_v3
from selection_diagnostics import classify, auc, evaluate_selection
ROOT=Path(__file__).resolve().parents[1]
SPEC=dict(version='three-layer-input-data-ablation-v1',
    arms=['v2-base','v3-base','v3-expanded'], methods=['ordered-gnn','global-mlp'], seed=20261030,
    hidden=24, steps=1200, batchSize=16, learningRate=.001, validationEvery=100, clipGradient=1.,
    loss='unchanged masked capture BCE + standardized successful-time MSE',
    checkpoint='minimum internal development BCE + timeMSE/train time variance; earliest tie',
    fit='whole static closure components only; uniform shuffled cycles, no outcome quotas',
    primary='internal whole-component development; external116 are repeatedly used exploratory diagnostics',
    policies=['legacy-threshold-time','probability-first','expected-time','time-only'],
    maximumRuns=6, maximumOptimizerSteps=7200, singleSeedPilot=True, retries=0,
    testOutcomesOpened=False, frontendReplacement=False)

def raw_graphs(rows,vocabulary,codec):
    graphs=[]
    for r in rows:
        g=codec(r,vocabulary); counts={}
        for v in r['static']['visits']: counts[v['instanceId']]=counts.get(v['instanceId'],0)+1
        graphs.append(dict(candidateId=r['candidateId'],componentId=r['componentId'],resourceTaskId=r['resourceTaskId'],
            layers=len({v['baseLayer'] for v in r['static']['visits']}),reusedEntities=sum(n>1 for n in counts.values()),
            functional=sum(e['modelName']!='1.glb' for e in r['static']['entities']),
            x=torch.tensor(g['nodeRaw'],dtype=torch.float32),edgeAttr=torch.tensor(g['edgeRaw'],dtype=torch.float32),
            globalAttr=torch.tensor(g['globalRaw'],dtype=torch.float32),model=torch.tensor(g['nodeModel']),mode=torch.tensor(g['nodeMode']),
            edgeIndex=torch.tensor(g['edgeIndex']).T.contiguous(),edgeType=torch.tensor(g['edgeType']),unknownCategories=g['unknownCategories']))
    return graphs

def evaluate(ps,ys):
    return dict(metrics=report_metrics(ps,ys),classification=classify(ps,ys),rocAUC=auc(ps,ys),
        selectors={policy:evaluate_selection(ps,ys,policy) for policy in SPEC['policies']})

def fit(method,arm,train,ys,dev,dy,vocabulary,normalizer,out):
    seed=SPEC['seed']; random.seed(seed); torch.manual_seed(seed)
    model=PlatformOrderedGNN(vocabulary,24) if method=='ordered-gnn' else GlobalMLP(hidden=24)
    opt=torch.optim.Adam(model.parameters(),lr=SPEC['learningRate']); gen=torch.Generator().manual_seed(seed+617)
    order=[];cursor=0;best=float('inf');best_step=None;state=None;history=[];started=time.monotonic()
    for step in range(1,SPEC['steps']+1):
        batch=[]
        while len(batch)<SPEC['batchSize']:
            if cursor==len(order): order=torch.randperm(len(train),generator=gen).tolist();cursor=0
            n=min(SPEC['batchSize']-len(batch),len(order)-cursor);batch+=order[cursor:cursor+n];cursor+=n
        model.train();opt.zero_grad(set_to_none=True)
        loss=masked_loss(model(collate([train[i] for i in batch])),[ys[i] for i in batch],normalizer['time'])
        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%SPEC['validationEvery']==0:
            ps=predictions(model,dev,normalizer['time']);m=report_metrics(ps,dy)['overall']
            criterion=m['bce']+m['timeMSE_s2']/normalizer['time']['std']**2
            history.append(dict(step=step,criterion=criterion,metrics=m))
            if criterion<best:best=criterion;best_step=step;state=copy.deepcopy(model.state_dict())
            print(json.dumps(dict(arm=arm,method=method,step=step,internalBCE=m['bce'],internalMAE=m['timeMAE_s'])),flush=True)
    model.load_state_dict(state);ps=predictions(model,dev,normalizer['time']);folder=out/arm/method;folder.mkdir(parents=True,exist_ok=False)
    ck=folder/'model.pt';torch.save(dict(state_dict=state,method=method,arm=arm,vocabulary=vocabulary,normalizer=normalizer,spec=SPEC,
        codecVersion='platform-candidate-physics-graph-v3' if arm.startswith('v3') else 'platform-static-ordered-graph-v2'),ck)
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    reload=PlatformOrderedGNN(saved['vocabulary'],24) if method=='ordered-gnn' else GlobalMLP(hidden=24);reload.load_state_dict(saved['state_dict'])
    if predictions(reload,dev,normalizer['time'])!=ps:raise ValueError('reload mismatch')
    write(folder/'history.json',history);write(folder/'internal-predictions.json',ps)
    result=dict(arm=arm,method=method,seed=seed,selectedStep=best_step,optimizerSteps=SPEC['steps'],checkpointReloadParity=True,
        checkpointSHA256=file_sha(ck),wallSeconds=time.monotonic()-started,internal=evaluate(ps,dy))
    write(folder/'report.json',result);return result

def verify_manifest(directory,name):
    m=read(directory/name)
    for f,h in m['files'].items():
        if file_sha(directory/f)!=h:raise ValueError('artifact drift: '+f)
    return m

def main():
    parser=argparse.ArgumentParser();parser.add_argument('supplement');parser.add_argument('--freeze-plan',action='store_true');a=parser.parse_args();supp=Path(a.supplement).resolve()
    code=['ml/train_three_layer_repair.py','ml/platform_training.py','ml/unified_platform_training.py','ml/platform_ordered_graph_v2.py',
        'ml/platform_candidate_graph_v3.py','ml/selection_diagnostics.py']
    plan=dict(spec=SPEC,staticFreezeSHA256=file_sha(supp/'freeze-manifest.json'),codePins={f:file_sha(ROOT/f) for f in code},
        frozenBeforeNewPhysics=True,externalValidationForCheckpointSelection=False)
    if a.freeze_plan:
        if (supp/'collection-protocol.json').exists() or (supp/'labels.json').exists():raise ValueError('cannot preregister after physics starts')
        target=supp/'training-plan.json';encoded_plan=json.dumps(plan,sort_keys=True,indent=2)+'\n'
        with target.open('x',encoding='utf8') as f:f.write(encoded_plan)
        print('Training plan frozen before new physics: '+str(target));return
    if read(supp/'training-plan.json')!=plan:raise ValueError('preregistered training plan or code changed')
    p=read(supp/'protocol.json');base=Path(p['dataset']);audit=read(supp/'label-audit.json')
    if not audit['trainingDataAdmitted'] or audit['testOutcomesOpened']:raise ValueError('no audited admission')
    freeze=verify_manifest(supp,'freeze-manifest.json');verify_manifest(supp,'label-manifest.json');verify_manifest(base,'freeze-manifest.json')
    for pins in [p['sourcePins'],p['historyPins'],p['exposurePins'],p['guardFiles']]:
        for f,h in pins.items():
            if file_sha(ROOT/f)!=h:raise ValueError('source drift: '+f)
    protocol=dict(spec=SPEC,staticContext=freeze['context'],labelAuditSHA256=file_sha(supp/'label-audit.json'),
        splitSHA256=file_sha(supp/'internal-split.json'),trainingPlanSHA256=file_sha(supp/'training-plan.json'),
        codePins={f:file_sha(ROOT/f) for f in code},torchVersion=str(torch.__version__),testOutcomesOpened=False)
    encoded=(json.dumps(protocol,sort_keys=True,separators=(',',':'))+'\n').encode();context=hashlib.sha256(encoded).hexdigest()
    out=ROOT/'ml/experiments/three-layer-repair/v1'/context
    if out.exists():raise ValueError('experiment already claimed; no repeat: '+str(out))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    split=read(supp/'internal-split.json');base_assign={a['candidateId']:a for a in split['baseAssignments']};roles={a['componentId']:a['role'] for a in split['assignments']}
    xs=jsonlines(base/'train.inputs.jsonl');ys=jsonlines(base/'train.labels.jsonl');validate_targets(xs,ys)
    for x,y in zip(xs,ys):x['componentId']=base_assign[x['candidateId']]['componentId'];y['componentId']=x['componentId']
    addx=[];addy=[]
    for r in read(supp/'labels.json')['rows']:
        x=read(r['inputFile'])
        # The frozen resource hash is an alias in the static lineage, never an outcome field.
        addx.append(x);addy.append(dict(candidateId=x['candidateId'],componentId=x['componentId'],**r['label']))
    lineage={r['id']:r for r in read(supp/'lineage.json')}
    for x in addx:x['resourceTaskId']=next(a.split(':',1)[1] for a in lineage[x['candidateId']]['aliases'] if a.startswith('resource:'))
    validate_targets(addx,addy)
    basefit=[(x,y) for x,y in zip(xs,ys) if roles[x['componentId']]=='fit'];base_dev=[(x,y) for x,y in zip(xs,ys) if roles[x['componentId']]=='internal-development']
    addfit=[(x,y) for x,y in zip(addx,addy) if roles[x['componentId']]=='fit'];add_dev=[(x,y) for x,y in zip(addx,addy) if roles[x['componentId']]=='internal-development']
    if not all((basefit,base_dev,addfit,add_dev)):raise ValueError('static whole-component split lacks a required cell; no adaptive repartition')
    dev=base_dev+add_dev;dx=[x for x,y in dev];dy=[y for x,y in dev]
    fit_components={x['componentId'] for x,y in basefit+addfit};dev_components={x['componentId'] for x in dx}
    if fit_components&dev_components:raise ValueError('component leakage')
    # No external validation inputs or labels have been read at this point.
    out.mkdir(parents=True,exist_ok=False);(out/'run-protocol.json').write_bytes(encoded)
    write(out/'claim.json',dict(context=context,state='running',maximumRuns=6,maximumSteps=7200))
    write(out/'split-audit.json',dict(baseFit=len(basefit),addedFit=len(addfit),baseInternal=len(base_dev),addedInternal=len(add_dev),
        fitCandidateIds=[x['candidateId'] for x,y in basefit+addfit],internalCandidateIds=[x['candidateId'] for x in dx],
        fitComponents=sorted(fit_components),internalComponents=sorted(dev_components),externalValidationForCheckpointSelection=False,testTargetsRead=False))
    results=[]
    for arm in SPEC['arms']:
        fitrows=basefit+(addfit if arm=='v3-expanded' else []);tx=[x for x,y in fitrows];ty=[y for x,y in fitrows]
        vocabulary=fit_vocabulary(tx);codec=codec_v3 if arm.startswith('v3') else codec_v2
        train=raw_graphs(tx,vocabulary,codec);graphs=raw_graphs(dx,vocabulary,codec);normalizer=fit_normalizer(train,ty)
        normalize(train,normalizer);normalize(graphs,normalizer)
        write(out/arm/'vocabulary.json',vocabulary);write(out/arm/'normalizer.json',normalizer)
        write(out/arm/'constant-internal.json',evaluate(constants(graphs,ty),dy))
        for method in SPEC['methods']:results.append(fit(method,arm,train,ty,graphs,dy,vocabulary,normalizer,out))
    # All six checkpoint bytes are frozen before loading the repeatedly-used external validation.
    checkpoint_pins={str(f.relative_to(out)).replace('\\','/'):file_sha(f) for f in out.rglob('model.pt')}
    write(out/'checkpoint-freeze.json',dict(context=context,files=checkpoint_pins,externalValidationTargetsRead=False))
    vx=jsonlines(base/'validation.inputs.jsonl');vy=jsonlines(base/'validation.labels.jsonl');validate_targets(vx,vy)
    for result in results:
        arm=result['arm'];method=result['method'];folder=out/arm/method;c=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        codec=codec_v3 if arm.startswith('v3') else codec_v2;graphs=raw_graphs(vx,c['vocabulary'],codec);normalize(graphs,c['normalizer'])
        model=PlatformOrderedGNN(c['vocabulary'],24) if method=='ordered-gnn' else GlobalMLP(hidden=24);model.load_state_dict(c['state_dict'])
        ps=predictions(model,graphs,c['normalizer']['time']);write(folder/'external-validation-predictions.json',ps)
        result['externalValidationExploratory']=evaluate(ps,vy)
        internal=read(folder/'internal-predictions.json');result['internalBase']=evaluate(internal[:len(base_dev)],dy[:len(base_dev)])
        result['internalAdded']=evaluate(internal[len(base_dev):],dy[len(base_dev):]);write(folder/'report.json',result)
    for f,h in checkpoint_pins.items():
        if file_sha(out/f)!=h:raise ValueError('checkpoint changed after external evaluation')
    report=dict(context=context,actualRuns=len(results),actualOptimizerSteps=sum(r['optimizerSteps'] for r in results),results=results,
        singleSeedPilot=True,noPromotionDecision=True,testOutcomesOpened=False,frontendModelChanged=False)
    write(out/'report.json',report);write(out/'claim.json',dict(context=context,state='complete',actualRuns=6,actualSteps=7200))
    write(out/'artifact-manifest.json',dict(context=context,files={str(f.relative_to(out)).replace('\\','/'):file_sha(f) for f in out.rglob('*')
        if f.is_file() and f.name not in ('artifact-manifest.json','claim.json')},testOutcomesOpened=False))
    print(json.dumps(dict(directory=str(out),actualRuns=len(results),actualOptimizerSteps=7200),indent=2),flush=True)

if __name__=='__main__':main()
