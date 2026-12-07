"""JSONL inference using the separately trained 16-body rendered-kit GNNs."""
import json,sys,time
from pathlib import Path
import torch
import physical_prefix_rank_v1 as rank
import controlled_prefix_rank_v2 as frozen
from rendered_kit_features_v1 import graph_from_decision
from train_rendered_kit_v1 import KitGNN

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);folder=Path(sys.argv[1]);read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    assert read(folder/'audit.json')['passed'];protocol=read(folder/'protocol.json');assert not protocol['spec'].get('smoke')
    members=[];started=time.monotonic()
    for seed in protocol['spec']['seeds']:
        ck=torch.load(folder/str(seed)/'model.pt',weights_only=True);net=KitGNN(ck['vocabulary'],ck['globalDim']);net.load_state_dict(ck['state_dict']);net.eval();members.append((net,ck))
    print(json.dumps(dict(ready=True,loadSeconds=time.monotonic()-started)),flush=True)
    for line in sys.stdin:
        request={}
        try:
            request=json.loads(line);assert request['method']=='gnn';started=time.monotonic();parents=request['request']['parents'];flat=[(p,a) for p in parents for a in p['actions']]
            raw={str(i):graph_from_decision(p['state'],a['action']) for i,(p,a) in enumerate(flat)};ck=members[0][1]
            graphs=frozen.frozen_graphs(raw,ck['vocabulary'],ck['normalizer']);ps=[rank.predict(net,graphs) for net,_ in members];mean=rank.ensemble(ps)
            values=[mean[str(i)] for i in range(len(flat))];scores=[];at=0
            for p in parents:n=len(p['actions']);scores.append(values[at:at+n]);at+=n
            result=dict(id=request['id'],scores=scores,scoreSeconds=time.monotonic()-started,decisions=len(flat))
        except Exception as e:result=dict(id=request.get('id'),error=repr(e))
        print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)
if __name__=='__main__':main()
