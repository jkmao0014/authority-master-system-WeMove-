"""Read-only task/context/actual float32 input overlap audit. No gate changes."""
import hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
import torch
from prepare_ideal_range_graph import encode_range
from prepare_ideal_length_graph_v2 import verify
from ideal_motion_graph_v1 import read_json,read_jsonl,write_json,write_jsonl,sha256_file
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'ml/data/phase6-ideal-range-generated/v2'
SHORT=ROOT/'ml/data/phase6-ideal-short-prefix-pilot/v1-corrected'
OUT=ROOT/'ml/data/phase6-ideal-prefix-isolation-audit/v1'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def tensor_fingerprint(graph):
    # DataLoader casts model inputs to float32. IDs/labels/masks never enter key.
    data={k:torch.tensor(graph[k],dtype=torch.float32).tolist() for k in ['nodeFeatures','edgeFeatures','globalFeatures']}
    data['edgeIndex']=graph['edgeIndex']
    return digest(data)

def conditional_fingerprint(row):
    return digest({k:row[k] for k in ['inventory','workspace','minRouteLength','maxRouteLength','nodes']})

def cross_groups(rows,key):
    buckets=defaultdict(list)
    for r in rows:buckets[r[key]].append(r)
    return {k:v for k,v in buckets.items() if len({r['split'] for r in v})>1}

def certificate_conflicts(rows):
    classes={r['completionLabel'] for r in rows if r['completionMask'] and r['completionLabel'] is not None}
    lengths=[r['bestObservedTotalLengthCells'] for r in rows if r['lengthLabelMask'] and r['exhausted']]
    return {'completionConflict':len(classes)>1,'exactLengthConflict':bool(lengths and max(lengths)-min(lengths)>1e-9)}

def main():
    if OUT.exists():raise ValueError('output-exists')
    verify(OLD);verify(SHORT)
    sources=[('range-v2',OLD),('short-v1-corrected',SHORT)]
    rows=[]
    for source,path in sources:
        for r in read_jsonl(path/'samples.jsonl'):
            if r['split'] not in ('train','validation'):raise ValueError('test-closed')
            item=dict(r,source=source,conditionalInputHash=conditional_fingerprint(r),tensorInputHash=tensor_fingerprint(encode_range(r)))
            rows.append(item)
    shape=cross_groups(rows,'prefixLineageId');condition=cross_groups(rows,'conditionalInputHash');tensor=cross_groups(rows,'tensorInputHash')
    shape_cases=[]
    for key,group in shape.items():
        conflict=certificate_conflicts(group)
        shape_cases.append({'prefixLineageId':key,'depth':len(group[0]['nodes']),'records':len(group),'taskCount':len({r['taskId'] for r in group}),'conditionalInputs':len({r['conditionalInputHash'] for r in group}),'tensorInputs':len({r['tensorInputHash'] for r in group}),**conflict,'examples':[{'sampleId':r['sampleId'],'taskId':r['taskId'],'split':r['split'],'source':r['source'],'completionLabel':r['completionLabel'],'labelStatus':r['labelStatus'],'exactLength':r['bestObservedTotalLengthCells'] if r['lengthLabelMask'] else None} for r in group[:6]]})
    records=[]
    for r in rows:
        records.append({'sampleId':r['sampleId'],'source':r['source'],'taskId':r['taskId'],'taskFamilyId':r['taskFamilyId'],'split':r['split'],'depth':len(r['nodes']),'prefixLineageId':r['prefixLineageId'],'conditionalInputHash':r['conditionalInputHash'],'tensorInputHash':r['tensorInputHash'],'shapeCrossSplit':r['prefixLineageId'] in shape,'conditionalInputCrossSplit':r['conditionalInputHash'] in condition,'tensorInputCrossSplit':r['tensorInputHash'] in tensor,'originalSupervisedEligible':r['supervisedEligible'],'originalLossMasks':r['lossMasks']})
    by_source={}
    for source,_ in sources:
        selected=[r for r in records if r['source']==source]
        by_source[source]={'records':len(selected),'originalEligible':sum(r['originalSupervisedEligible'] for r in selected),'shapeCrossSplit':sum(r['shapeCrossSplit'] for r in selected),'conditionalInputCrossSplit':sum(r['conditionalInputCrossSplit'] for r in selected),'tensorInputCrossSplit':sum(r['tensorInputCrossSplit'] for r in selected),'shapeOverlapButDistinctTensorContext':sum(r['shapeCrossSplit'] and not r['tensorInputCrossSplit'] for r in selected)}
    tensor_conflicts=[{'tensorInputHash':k,**certificate_conflicts(v)} for k,v in tensor.items() if any(certificate_conflicts(v).values())]
    report={'rows':len(rows),'sources':by_source,'crossSplitShapeGroups':len(shape),'crossSplitConditionalInputGroups':len(condition),'crossSplitTensorInputGroups':len(tensor),'shapeGroupsWithCompletionDisagreement':sum(x['completionConflict'] for x in shape_cases),'shapeGroupsWithExactLengthDisagreement':sum(x['exactLengthConflict'] for x in shape_cases),'tensorConflictGroups':tensor_conflicts,'shortDepths':{str(d):{'records':sum(r['depth']==d and r['source']=='short-v1-corrected' for r in records),'shapeCrossSplit':sum(r['depth']==d and r['source']=='short-v1-corrected' and r['shapeCrossSplit'] for r in records)} for d in [3,4,5,6]},'scope':'range-v2-plus-32-short-pilot-only','normalizationFitted':False,'inferencePerformed':False,'trainingPerformed':False,'testUsed':False,'eligibilityChanged':False,'splitChanged':False,'formalTrainingEligible':False,'warning':'Different input hashes do not prove absence of semantic or family leakage; no current quarantine is lifted.'}
    OUT.mkdir(parents=True)
    write_json(OUT/'report.json',report);write_jsonl(OUT/'record-audit.jsonl',records);write_jsonl(OUT/'shape-overlap-cases.jsonl',shape_cases)
    code=['ml/audit_ideal_prefix_isolation_v1.py','ml/prepare_ideal_range_graph.py','ml/train_ideal_prefix_feasibility.py','ml/train_ideal_prefix_gnn.py']
    write_json(OUT/'manifest.json',{'sourceManifestHashes':{str(path.relative_to(ROOT)).replace('\\','/'):sha256_file(path/'manifest.json') for _,path in sources},'codeHashes':{f:sha256_file(ROOT/f) for f in code},'files':{f.name:sha256_file(f) for f in OUT.iterdir() if f.is_file()}})
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
