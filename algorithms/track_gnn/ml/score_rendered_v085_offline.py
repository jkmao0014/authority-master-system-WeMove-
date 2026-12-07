"""Manifest-checked .85 checkpoint inference only; no rollout labels or training."""
import sys,json,time
from pathlib import Path
import torch
from train_rendered_v085_v1 import read,sha,V085GNN
from rendered_v085_features_v1 import graph_from_decision
from controlled_prefix_rank_v2 import frozen_graphs
import physical_prefix_rank_v1 as rank

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);folder=Path(sys.argv[1]).resolve();protocol=read(folder/'protocol.json');manifest=read(folder/'review-manifest.json')
    assert read(folder/'audit.json')['passed'] and manifest['passed']
    for f,h in manifest['files'].items():assert sha(folder/f)==h,f
    assert protocol['spec']['initialSpeed_mps']==.85 and protocol['spec']['gravity']==9.81
    members=[]
    for seed in protocol['spec']['seeds']:
        ck=torch.load(folder/str(seed)/'model.pt',weights_only=True);net=V085GNN(ck['vocabulary']);net.load_state_dict(ck['state_dict']);net.eval();members.append((net,ck))
    print(json.dumps(dict(ready=True,modelId=protocol['spec']['version'],manifestSHA256=sha(folder/'review-manifest.json'))),flush=True)
    for line in sys.stdin:
        request={}
        try:
            request=json.loads(line);assert request['method']=='gnn';started=time.monotonic();parents=request['request']['parents'];flat=[(p,a) for p in parents for a in p['actions']]
            raw={str(i):graph_from_decision(p['state'],a['action']) for i,(p,a) in enumerate(flat)}
            with torch.inference_mode():
                ps=[rank.predict(net,frozen_graphs(raw,ck['vocabulary'],ck['normalizer'])) for net,ck in members]
            mean=rank.ensemble(ps);scores=[];at=0
            for p in parents:n=len(p['actions']);scores.append([mean[str(i)] for i in range(at,at+n)]);at+=n
            result=dict(id=request['id'],scores=scores,scoreSeconds=time.monotonic()-started,decisions=len(flat),modelId=protocol['spec']['version'])
        except Exception as e:result=dict(id=request.get('id'),error=repr(e))
        print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)

if __name__=='__main__':main()
