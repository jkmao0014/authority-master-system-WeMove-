"""P54-AA TRAIN-only smallset memorization diagnosis, never a deployable model."""
import io
import math
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
import unified_physical_graph as base
import component_supervision_development as prior

ROOT=base.ROOT
audit=prior.audit
VERSION='physical120-smallset-learnability-p54aa-v1'
EXPERIMENT='ml/experiments/observed-validation-development/p54z-v1/8400813d9312517b'
QA='output/component-supervision-development-qa/p54z-v1/2026-10-24T01-20-48-642Z'
PARENT=ROOT/'ml/experiments/observed-validation-development/p54aa-v1'
METHODS=('free-logit-control','ordered-capture-only','ordered-full-multitask')
SEEDS=prior.SEEDS
MILESTONES=(0,1,10,30,60,100,200,300)
SPEC=dict(trainingGraphs=16,captureContrastPairs=9,contrastComponents=6,seeds=list(SEEDS),methods=list(METHODS),
    steps=300,maximumNewRuns=6,maximumNewOptimizerSteps=1800,optimizer='Adam',weightDecay=0.,
    gnnLearningRate=.001,freeLogitLearningRate=.05,
    controlMeaning='one logit per TRAIN candidate; label/mask/optimization positive control, not a graph predictor or a fair model baseline',
    encoder='unchanged P54X OrderedPhysicalGNN, hidden24,23986parameters; fresh original seeds, no VAL-selected weights',
    subset='all unique TRAIN candidates in all9 known opposite-capture static pairs, original TRAIN order; no cherry-picking',
    captureOnlyObjective='mean capture BCE on16 available labels only; regression/failure heads unused',
    fullObjective='unchanged P54Z ordered-component-contrast formula, applied to16 routes and their original contained pairs; not identical to TRAIN120 optimization',
    normalization='unchanged frozen TRAIN120 statistics, never refit on16/VAL/test',
    endpoint='fixed final step300; no early stop, best-epoch selection, seed selection or extension after failure',
    milestones=list(MILESTONES),classificationThreshold=.5,
    memorizationGate=dict(accuracy=1.,pairConcordance=1.,maximumCaptureBCE=.2),
    meaning='TRAIN memorization/learnability under a bounded new diagnostic regime, not validation/generalization/search improvement',
    collisionAudit='exact float32 model input tensors in stored node/edge order; no candidateId/labels; not a graph-isomorphism proof',
    runtime=dict(device='cpu',threads=1,deterministic=True),validationGraphLabelsParsed=0,validationGradientSteps=0,
    normalizationRefit=False,physicalRuns=0,testOpeningAuthorized=False,webReplacementAuthorized=False,
    diagnosticOnly=True,formalTrainingEligible=False)
CODE=['ml/smallset_physical_learnability.py','ml/train_smallset_physical_learnability.py','scripts/run-smallset-physical-learnability.mjs']
MODEL_INPUTS=('x','model','mode','xRawKind','edgeIndex','edgeAttr','edgeType','globalAttr')


@contextmanager
def train_only_guard():
    original_text=Path.read_text;original_init=audit.ObservedValidationDataset.__init__
    def text(path,*args,**kwargs):
        if path.name in ('validation-new.jsonl','test-sealed-new.jsonl'):raise ValueError('P54AA non-TRAIN graph parsing forbidden')
        return original_text(path,*args,**kwargs)
    def init(self,directory,role):
        if role!='train-new':raise ValueError('P54AA non-TRAIN Dataset forbidden')
        original_init(self,directory,role)
    with patch.object(Path,'read_text',text),patch.object(audit.ObservedValidationDataset,'__init__',init):yield


def load_subset():
    # Only metadata/manifests and byte hashes from Z. Never call its two-role loader.
    audit.pin(QA,'output-manifest.json');proof=base.read(ROOT/QA/'verification-report.json')
    if not proof['allEngineeringChecksPassed'] or proof['freshChecks']!=550 or proof['testOpened']:raise ValueError('P54AA Z readiness')
    for f,h in proof['sourceHashes'].items():
        if base.file_sha(ROOT/f)!=h:raise ValueError('P54AA Z source drift')
    p=base.read(ROOT/EXPERIMENT/'protocol.json');h=base.file_sha(ROOT/EXPERIMENT/'protocol.json')
    if p['version']!=prior.VERSION or p['specification']!=prior.SPEC or base.read(ROOT/EXPERIMENT/'protocol-manifest.json')['protocolSHA256']!=h:
        raise ValueError('P54AA Z protocol drift')
    for f,v in {**p['codeHashes'],**p['inputHashes']}.items():
        if base.file_sha(ROOT/f)!=v:raise ValueError('P54AA Z dependency drift')
    manifest=audit.pin(EXPERIMENT,'result-manifest.json')
    for rid,v in manifest['newRuns'].items():
        rd=EXPERIMENT+'/runs/'+rid;audit.pin(rd,'run-manifest.json')
        if base.file_sha(ROOT/rd/'run-manifest.json')!=v:raise ValueError('P54AA Z run drift')
    dataset,pairs=audit.load_train();by_id={g['candidateId']:g for g in dataset}
    contrast=[p for p in pairs if len({by_id[c]['labels']['classificationRaw'][0] for c in p['candidateIds']})==2]
    ids={c for p in contrast for c in p['candidateIds']};graphs=[g for g in dataset if g['candidateId'] in ids]
    contained=[p for p in pairs if set(p['candidateIds'])<=ids]
    if len(contrast)!=9 or len(graphs)!=16 or len({p['componentId'] for p in contrast})!=6:raise ValueError('P54AA fixed TRAIN subset changed')
    for g in graphs:
        if g['reservedRole']!='train-new' or not g['labels']['classificationLossMask'][0]:raise ValueError('P54AA unavailable capture target')
    return dataset,graphs,contained,contrast


def input_hashes():
    result=prior.input_hashes()
    for directory,name in [(QA,'output-manifest.json'),(EXPERIMENT,'result-manifest.json')]:
        d=ROOT/directory;m=base.read(d/name)
        for f in [name,*m['files']]:result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    d=ROOT/EXPERIMENT
    for f in ('protocol.json','protocol-manifest.json','freeze-record.json','development-admission.json','preservation-report.json'):
        result[(d/f).relative_to(ROOT).as_posix()]=base.file_sha(d/f)
    for rid in prior.run_ids():
        rd=d/'runs'/rid
        for f in ['run-manifest.json',*base.read(rd/'run-manifest.json')['files']]:result[(rd/f).relative_to(ROOT).as_posix()]=base.file_sha(rd/f)
    return result


def run_ids():return [f'{method}-{seed}' for seed in SEEDS for method in METHODS]


def collision_audit(graphs):
    groups=defaultdict(list);fingerprints=[]
    for g in graphs:
        batch=prior.graph.collate([g]);h=audit.spatial.batch_hash({k:batch[k] for k in MODEL_INPUTS})
        row=dict(candidateId=g['candidateId'],inputTensorSHA256=h,captureLabel=g['labels']['classificationRaw'][0])
        fingerprints.append(row);groups[h].append(row)
    conflicts=[dict(inputTensorSHA256=h,candidateIds=[r['candidateId'] for r in rows],captureLabels=[r['captureLabel'] for r in rows])
        for h,rows in groups.items() if len({r['captureLabel'] for r in rows})>1]
    return dict(rows=fingerprints,exactInputGroups=len(groups),contradictoryExactInputGroups=conflicts,
        meaning=SPEC['collisionAudit'],formalTrainingEligible=False)


def prepare():
    with train_only_guard():
        dataset,graphs,pairs,contrast=load_subset()
        protocol=dict(version=VERSION,specification=SPEC,runOrder=run_ids(),trainingCandidateIds=[g['candidateId'] for g in graphs],
            trainingPairIds=[p['pairId'] for p in pairs],captureContrastPairIds=[p['pairId'] for p in contrast],
            trainingSubsetGraphHashes={g['candidateId']:base.sha(g) for g in graphs},
            inputHashes=input_hashes(),codeHashes={f:base.file_sha(ROOT/f) for f in CODE},
            runtime=base.read(ROOT/EXPERIMENT/'protocol.json')['runtime'],
            authorization=dict(source='user 继续 after P54Z next-step smallset learnability diagnosis',maximumNewRuns=6,maximumOptimizerSteps=1800,
                trainingRole='train-new',validationUse='none',rawSourceFlagsRewritten=False,testOpeningAuthorized=False),
            diagnosticOnly=True,formalTrainingEligible=False)
        h=base.sha(protocol);directory=PARENT/h[:16]
        prior.core.immutable(directory/'protocol.json',protocol);prior.core.immutable(directory/'protocol-manifest.json',dict(protocolSHA256=h))
        prior.core.immutable(directory/'diagnostic-admission.json',dict(protocolSHA256=h,authorizedRunIds=run_ids(),
            optimizationCandidateIds=protocol['trainingCandidateIds'],maximumNewRuns=6,maximumOptimizerSteps=1800,
            diagnosticOnly=True,testOpeningAuthorized=False,formalTrainingEligible=False))
        prior.core.immutable(directory/'input-collision-audit.json',collision_audit(graphs))
        if not (directory/'freeze-record.json').exists():
            if (directory/'runs').exists():raise ValueError('P54AA late freeze')
            prior.core.immutable(directory/'freeze-record.json',dict(protocolSHA256=h,beforeAnyNewTrainingRun=True,
                frozenAtUtc=datetime.now(timezone.utc).isoformat(),diagnosticOnly=True,formalTrainingEligible=False))
        return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,trainingGraphs=16,runs=6,maximumOptimizerSteps=1800)


def load_plan(directory):
    directory=(ROOT/directory).resolve();p=base.read(directory/'protocol.json');h=base.file_sha(directory/'protocol.json')
    if (directory.parent!=PARENT.resolve() or directory.name!=h[:16] or p['version']!=VERSION or p['specification']!=SPEC or p['runOrder']!=run_ids()
            or base.read(directory/'protocol-manifest.json')['protocolSHA256']!=h):raise ValueError('P54AA protocol drift')
    if p['inputHashes']!=input_hashes() or p['codeHashes']!={f:base.file_sha(ROOT/f) for f in CODE}:raise ValueError('P54AA input/code drift')
    dataset,graphs,pairs,contrast=load_subset();a=base.read(directory/'diagnostic-admission.json');f=base.read(directory/'freeze-record.json')
    if (p['trainingCandidateIds']!=[g['candidateId'] for g in graphs] or p['trainingPairIds']!=[p['pairId'] for p in pairs]
            or p['captureContrastPairIds']!=[p['pairId'] for p in contrast] or p['trainingSubsetGraphHashes']!={g['candidateId']:base.sha(g) for g in graphs}
            or a['protocolSHA256']!=h or a['authorizedRunIds']!=run_ids() or a['optimizationCandidateIds']!=p['trainingCandidateIds']
            or a['maximumNewRuns']!=6 or a['maximumOptimizerSteps']!=1800 or a['testOpeningAuthorized']
            or f['protocolSHA256']!=h or not f['beforeAnyNewTrainingRun']):raise ValueError('P54AA subset/admission/freeze drift')
    if base.read(directory/'input-collision-audit.json')!=collision_audit(graphs):raise ValueError('P54AA input collision drift')
    return directory,h,dataset,graphs,pairs,contrast


class FreeLogitControl(torch.nn.Module):
    def __init__(self,ids):super().__init__();self.ids=list(ids);self.logits=torch.nn.Parameter(torch.zeros(len(ids)))
    def forward(self,batch):
        if batch['candidateId']!=self.ids:raise ValueError('P54AA lookup control fixed TRAIN IDs/order only')
        return dict(capture=self.logits)


def build_model(method,registry,ids):
    if method=='free-logit-control':return FreeLogitControl(ids)
    if method in METHODS[1:]:return prior.build_model(prior.BASELINE,registry)
    raise ValueError('P54AA unknown diagnostic method')


def validate_batch(batch):
    if len(batch['candidateId'])!=16 or len(set(batch['candidateId']))!=16 or set(batch['reservedRole'])!={'train-new'}:
        raise ValueError('P54AA exact TRAIN16 batch required')
    if not batch['classificationLossMask'][:,0].all() or set(batch['classification'][:,0].tolist())!={0,1}:
        raise ValueError('P54AA both known capture classes required')


def objective(output,batch,pairs,method):
    validate_batch(batch)
    if method not in METHODS:raise ValueError('P54AA unknown objective')
    if any(not torch.isfinite(v).all() for v in output.values()):raise ValueError('P54AA nonfinite output')
    if method=='ordered-full-multitask':return prior.objective(output,batch,pairs,'ordered-component-contrast')[0]
    return F.binary_cross_entropy_with_logits(output['capture'],batch['classification'][:,0].float())


def measure(model,batch,contrast):
    validate_batch(batch);model.eval()
    with torch.no_grad():out={k:v.detach() for k,v in model(batch).items()}
    if any(not torch.isfinite(v).all() for v in out.values()):raise ValueError('P54AA nonfinite diagnostic predictions')
    logits=out['capture'];prob=torch.sigmoid(logits);labels=batch['classification'][:,0];pred=prob>=.5
    ids={c:i for i,c in enumerate(batch['candidateId'])};correct=0;ties=0;details=[]
    for p in contrast:
        a,b=[ids[c] for c in p['candidateIds']];sign=int(labels[a])-int(labels[b])
        if sign not in (-1,1) or p.get('reservedRole','train-new')!='train-new':raise ValueError('P54AA invalid capture contrast')
        margin=sign*float(logits[a]-logits[b]);credit=.5 if margin==0 else float(margin>0);correct+=credit;ties+=margin==0
        details.append(dict(pairId=p['pairId'],candidateIds=p['candidateIds'],signedLogitMargin=margin,concordanceCredit=credit))
    accuracy=float((pred==labels.bool()).float().mean());bce=float(F.binary_cross_entropy_with_logits(logits,labels.float()))
    balanced=sum(float((pred[labels==c]==bool(c)).float().mean()) for c in (0,1))/2
    metrics=dict(routes=16,captured=int(labels.sum()),accuracy=accuracy,balancedAccuracy=balanced,captureBCE=bce,
        captureContrastPairs=len(details),captureContrastCorrectCredit=correct,captureContrastTies=ties,pairConcordance=correct/len(details))
    metrics['memorizationGatePassed']=accuracy==1. and metrics['pairConcordance']==1. and bce<=.2
    rows=[dict(candidateId=cid,componentId=batch['componentId'][i],reservedRole='train-new',captureLabel=int(labels[i]),
        captureLogit=float(logits[i]),captureProbability=float(prob[i]),predictedCapture=bool(pred[i]),diagnosticOnly=True,formalTrainingEligible=False)
        for i,cid in enumerate(batch['candidateId'])]
    base.finite([metrics,rows,details]);return metrics,rows,details


def train_one(dataset,graphs,pairs,contrast,method,seed):
    if method not in METHODS or seed not in SEEDS:raise ValueError('P54AA unregistered diagnostic run')
    prior.core.configure();torch.manual_seed(seed);batch=prior.graph.collate(graphs);validate_batch(batch)
    model=build_model(method,dataset.registry,batch['candidateId']);initial=audit.spatial.batch_hash(model.state_dict())
    if method!='free-logit-control':
        old=next(b for b in prior.baseline_bindings() if b['seed']==seed)
        if initial!=audit.sha_metadata(ROOT/old['runDirectory']/'report.json','initialTensorStateSHA256'):raise ValueError('P54AA original initialization mismatch')
    lr=.05 if method=='free-logit-control' else .001
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=0.);history=[];milestones=[];initial_metrics,initial_rows,_=measure(model,batch,contrast)
    milestones.append(dict(step=0,metrics=initial_metrics));unused=set();input_hash=audit.spatial.batch_hash(batch)
    for step in range(1,301):
        model.train();optimizer.zero_grad(set_to_none=True);out=model(batch);loss=objective(out,batch,pairs,method)
        if not torch.isfinite(loss):raise ValueError('P54AA nonfinite loss')
        loss.backward();active=[p.grad for p in model.parameters() if p.grad is not None]
        unused.update(name for name,p in model.named_parameters() if p.grad is None)
        if not active or any(not torch.isfinite(g).all() for g in active):raise ValueError('P54AA missing/nonfinite active gradients')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise ValueError('P54AA nonfinite weights')
        history.append(dict(step=step,preUpdateObjective=float(loss.detach()),finiteActiveGradients=True,activeGradientParameterTensors=len(active)))
        if step in MILESTONES:
            metrics,_,_=measure(model,batch,contrast);milestones.append(dict(step=step,metrics=metrics))
            print(f'P54AA {method} seed={seed} step={step}/300 TRAINacc={metrics["accuracy"]:.4f} pairs={metrics["captureContrastCorrectCredit"]}/9 BCE={metrics["captureBCE"]:.5f}',file=__import__('sys').stderr,flush=True)
    final_metrics,rows,details=measure(model,batch,contrast);final=audit.spatial.batch_hash(model.state_dict())
    if final==initial or audit.spatial.batch_hash(batch)!=input_hash:raise ValueError('P54AA no learning/input mutation')
    report=dict(method=method,seed=seed,steps=300,optimizerSteps=300,learningRate=lr,optimizationGraphs=16,validationGradientSteps=0,
        initialTensorStateSHA256=initial,finalTensorStateSHA256=final,parameterCount=sum(p.numel() for p in model.parameters()),
        initial=initial_metrics,final=final_metrics,milestones=milestones,unusedParameterNames=sorted(unused),allActiveGradientsFinite=True,
        finalStateOnly=True,checkpointSelection='none; fixed final step300',validationGraphLabelsParsed=0,
        diagnosticOnly=True,webReplacement=False,testOpened=False,formalTrainingEligible=False)
    return model.state_dict(),report,history,initial_rows,rows,details


def verify_run(directory,h,dataset,graphs,pairs,contrast,method,seed):
    manifest=base.read(directory/'run-manifest.json')
    expected={'claim.json','diagnostic-final.pt','report.json','learning-curves.json','initial-train-predictions.jsonl','final-train-predictions.jsonl','capture-pair-details.json'}
    if manifest['protocolSHA256']!=h or manifest['method']!=method or manifest['seed']!=seed or set(manifest['files'])!=expected:raise ValueError('P54AA run identity/files')
    for f,v in manifest['files'].items():
        if base.file_sha(directory/f)!=v:raise ValueError('P54AA run drift')
    ck=torch.load(directory/'diagnostic-final.pt',map_location='cpu',weights_only=True);report=base.read(directory/'report.json');history=base.read(directory/'learning-curves.json')
    if (ck['protocolSHA256']!=h or ck['method']!=method or ck['seed']!=seed or ck['step']!=300 or not ck['diagnosticOnly']
            or report['method']!=method or report['seed']!=seed or audit.spatial.batch_hash(ck['stateDict'])!=report['finalTensorStateSHA256']
            or len(history)!=300 or [r['step'] for r in history]!=list(range(1,301)) or report['optimizerSteps']!=300
            or [r['step'] for r in report['milestones']]!=list(MILESTONES) or not report['finalStateOnly']):raise ValueError('P54AA checkpoint/budget mismatch')
    torch.manual_seed(seed);batch=prior.graph.collate(graphs);model=build_model(method,dataset.registry,batch['candidateId'])
    if audit.spatial.batch_hash(model.state_dict())!=report['initialTensorStateSHA256']:raise ValueError('P54AA initial state drift')
    initial,rows,_=measure(model,batch,contrast)
    if initial!=report['initial'] or b''.join(base.encode(r) for r in rows)!=(directory/'initial-train-predictions.jsonl').read_bytes():raise ValueError('P54AA initial reproduction')
    model.load_state_dict(ck['stateDict']);final,rows,details=measure(model,batch,contrast)
    if (final!=report['final'] or b''.join(base.encode(r) for r in rows)!=(directory/'final-train-predictions.jsonl').read_bytes()
            or details!=base.read(directory/'capture-pair-details.json')):raise ValueError('P54AA final reproduction')
    return report


def aggregate(reports,collision):
    methods={m:[dict(seed=r['seed'],**r['final']) for r in reports if r['method']==m] for m in METHODS}
    control=all(r['memorizationGatePassed'] for r in methods[METHODS[0]])
    capture=all(r['memorizationGatePassed'] for r in methods[METHODS[1]])
    full=all(r['memorizationGatePassed'] for r in methods[METHODS[2]])
    if not control:interpretation='positive control failed; do not attribute failure to GNN representation'
    elif collision['contradictoryExactInputGroups']:interpretation='contradictory exact graph inputs detected; deterministic graph model cannot separate those labels'
    elif capture and not full:interpretation='capture-only fits TRAIN16 under this regime; shared multitask optimization is a candidate issue, not a unique causal proof for TRAIN120'
    elif capture and full:interpretation='both GNN objectives fit TRAIN16 under this regime; no generalization or full-pool advantage is established'
    else:interpretation='GNN did not pass both-seed memorization gate in this fixed budget; examine representation/optimization, not proof of impossibility or data scarcity alone'
    return dict(version=VERSION,trainingGraphs=16,captureContrastPairs=9,methods=methods,positiveControlPassed=control,
        captureOnlyBothSeedsPassed=capture,fullMultitaskBothSeedsPassed=full,interpretation=interpretation,
        contradictoryExactInputGroups=len(collision['contradictoryExactInputGroups']),newRuns=6,newOptimizerSteps=1800,
        validationGraphLabelsParsed=0,newPhysicalRuns=0,webReplacementAuthorized=False,testOpened=False,diagnosticOnly=True,formalTrainingEligible=False,
        limitations=['TRAIN subset selected using TRAIN capture labels only; no independent validation or test performance',
            '300steps on16 routes is not the same regime as60steps on120; cannot isolate a unique cause of earlier failure',
            'free logits use candidate identities and different learning rate as a positive control, not a model/search baseline',
            'exact tensor hash audit does not prove non-isomorphism or feature sufficiency','diagnostic weights must not replace deployed or frozen research models'])


def train(directory,verify_only=False):
    with train_only_guard():
        directory,h,dataset,graphs,pairs,contrast=load_plan(directory);reports=[];new_runs=0;new_steps=0
        for seed in SEEDS:
            for method in METHODS:
                rd=directory/'runs'/f'{method}-{seed}'
                if (rd/'run-manifest.json').exists():reports.append(verify_run(rd,h,dataset,graphs,pairs,contrast,method,seed));continue
                if verify_only:raise ValueError('P54AA incomplete run; verification cannot fit')
                if (rd/'claim.json').exists():raise ValueError('P54AA interrupted claim needs review; no automatic repeat')
                prior.core.immutable(rd/'claim.json',dict(protocolSHA256=h,method=method,seed=seed,maximumOptimizerSteps=300,startedAtUtc=datetime.now(timezone.utc).isoformat()))
                state,r,history,initial,final,details=train_one(dataset,graphs,pairs,contrast,method,seed);buffer=io.BytesIO()
                torch.save(dict(version=VERSION,protocolSHA256=h,method=method,seed=seed,step=300,stateDict=state,diagnosticOnly=True,formalTrainingEligible=False),buffer)
                files={'diagnostic-final.pt':buffer.getvalue(),'report.json':base.encode(r),'learning-curves.json':base.encode(history),
                    'initial-train-predictions.jsonl':b''.join(base.encode(row) for row in initial),
                    'final-train-predictions.jsonl':b''.join(base.encode(row) for row in final),'capture-pair-details.json':base.encode(details)}
                for f,b in files.items():prior.core.immutable(rd/f,b)
                prior.core.immutable(rd/'run-manifest.json',dict(protocolSHA256=h,method=method,seed=seed,files={f:base.file_sha(rd/f) for f in list(files)+['claim.json']}))
                reports.append(verify_run(rd,h,dataset,graphs,pairs,contrast,method,seed));new_runs+=1;new_steps+=300
        result=aggregate(reports,base.read(directory/'input-collision-audit.json'))
        if verify_only and not (directory/'diagnostic-report.json').exists():raise ValueError('P54AA missing aggregate')
        prior.core.immutable(directory/'diagnostic-report.json',result)
        manifest=dict(protocolSHA256=h,files={f:base.file_sha(directory/f) for f in ['diagnostic-report.json','input-collision-audit.json']},
            runs={rid:base.file_sha(directory/'runs'/rid/'run-manifest.json') for rid in run_ids()})
        if verify_only and not (directory/'result-manifest.json').exists():raise ValueError('P54AA missing manifest')
        prior.core.immutable(directory/'result-manifest.json',manifest)
        return dict(output=directory.relative_to(ROOT).as_posix(),protocolSHA256=h,completedRuns=6,newRunsThisInvocation=new_runs,
            optimizerStepsThisInvocation=new_steps,totalDiagnosticOptimizerSteps=1800,positiveControlPassed=result['positiveControlPassed'],
            captureOnlyBothSeedsPassed=result['captureOnlyBothSeedsPassed'],fullMultitaskBothSeedsPassed=result['fullMultitaskBothSeedsPassed'],
            validationGraphLabelsParsed=0,newPhysicalRuns=0,testOpened=False,diagnosticOnly=True,formalTrainingEligible=False)
