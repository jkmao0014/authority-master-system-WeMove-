"""Static-only web inference; loads exact checkpoints, no label or trace reader."""
import json,sys
import torch
from platform_training import read,file_sha
from train_three_layer_repair import ROOT,raw_graphs as base_graphs,codec_v3,normalize,PlatformOrderedGNN,predictions
from drop_context_ablation import raw_graphs,normalized_graphs
from local_static_classifier_v1 import features,normalize_features
from gnn_local_shortcut_v1 import LocalShortcutGNN,attach_context,predict
from unified_platform_training import ensemble

def run(payload):
    bundle=read(ROOT/'assets/data/platform-web/v1/model.json');arm=payload.get('arm',bundle['defaultArm']);rows=payload['rows']
    if arm not in bundle['arms'] or not 1<=len(rows)<=64:raise ValueError('invalid model arm/candidate count')
    for f,h in bundle['sourcePins'].items():
        if file_sha(ROOT/f)!=h:raise ValueError('model source mismatch: '+f)
    for r in rows:
        if r.get('environmentHash')!=bundle['environmentHash']:raise ValueError('physics environment mismatch')
        r.setdefault('componentId','web');r.setdefault('resourceTaskId','web')
    item=bundle['timeModel']
    if file_sha(ROOT/item['file'])!=item['SHA256']:raise ValueError('time checkpoint mismatch')
    ck=torch.load(ROOT/item['file'],map_location='cpu',weights_only=True)
    net=PlatformOrderedGNN(bundle['timeVocabulary'],24);net.load_state_dict(ck['state_dict'])
    graphs=base_graphs(rows,bundle['timeVocabulary'],codec_v3);normalize(graphs,bundle['timeNormalizer']);times=predictions(net,graphs,bundle['timeNormalizer']['time'])
    sets=[]
    for item in bundle['checkpoints'][arm]:
        if file_sha(ROOT/item['file'])!=item['SHA256']:raise ValueError('classifier checkpoint mismatch')
        ck=torch.load(ROOT/item['file'],map_location='cpu',weights_only=True)
        gs=raw_graphs(rows,ck['vocabulary']);normalized_graphs(gs,ck['normalizer']['graph'])
        local=normalize_features(features(rows,ck['vocabulary']),ck['normalizer']['route'])[:,:85]
        model=LocalShortcutGNN(ck['vocabulary']);model.load_state_dict(ck['state_dict'])
        sets.append(predict(model,attach_context(gs,local,arm),times))
    result=ensemble(sets)
    for i,p in enumerate(result):p['scoreRange']=[min(s[i]['captureProbability'] for s in sets),max(s[i]['captureProbability'] for s in sets)]
    return dict(modelId=bundle['modelId'],arm=arm,environmentHash=bundle['environmentHash'],predictions=result)

if __name__=='__main__':
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:print(json.dumps(run(json.load(sys.stdin)),ensure_ascii=True),flush=True)
    except Exception as e:print(str(e),file=sys.stderr);sys.exit(1)
