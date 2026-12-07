"""Persistent frozen-checkpoint scorer for partial-state/action batches. JSONL only."""
import json
import sys
import time
import torch
import controlled_prefix_rank_v2 as frozen
import physical_prefix_rank_v1 as rank
from physical_prefix_data_v1 import graph_from_decision
MODEL=frozen.ROOT/'ml/experiments/controlled-prefix-ranking/v2/78ee0b67953b087740928ea56d90a80e9031db3c94e08e6810b951426082132d'

class Scorer:
    def __init__(self,model_directory):
        from pathlib import Path
        selected=Path(model_directory).resolve();assert frozen.read(selected/'audit.json')['passed']
        self.members={};self.prior=frozen.read(MODEL/'baseline-prior.json')['modelLogPreference']
        for kind in ('gnn','mlp'):
            self.members[kind]=[]
            for seed in (20261112,20261113,20261114):
                ck=torch.load(selected/kind/str(seed)/'model.pt',weights_only=True)
                net=rank.model(kind,ck['vocabulary'],ck['mlpDim']);net.load_state_dict(ck['state_dict']);net.eval()
                self.members[kind].append((net,ck['vocabulary'],ck['normalizer']))

    def score(self,method,request):
        started=time.perf_counter();assert method in ('gnn','mlp','rule','random')
        flat=[(parent,action) for parent in request['parents'] for action in parent['actions']]
        if method in ('rule','random'):
            values=[self.prior.get(a['action']['visit']['modelName'],0.) if method=='rule' else 0. for p,a in flat]
        else:
            raw={str(i):graph_from_decision(p['state'],a['action']) for i,(p,a) in enumerate(flat)}
            first=self.members[method][0];graphs=frozen.frozen_graphs(raw,first[1],first[2]);predictions=[]
            for net,vocab,norm in self.members[method]:
                assert vocab==first[1] and norm==first[2];predictions.append(rank.predict(net,graphs))
            mean=rank.ensemble(predictions);values=[mean[str(i)] for i in range(len(flat))]
        scores=[];at=0
        for parent in request['parents']:
            n=len(parent['actions']);scores.append(values[at:at+n]);at+=n
        return dict(scores=scores,scoreSeconds=time.perf_counter()-started,decisions=len(flat))

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);started=time.perf_counter();scorer=Scorer(sys.argv[1])
    print(json.dumps(dict(ready=True,torchVersion=str(torch.__version__),loadSeconds=time.perf_counter()-started)),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line);result=scorer.score(request['method'],request['request']);result['id']=request['id']
        except Exception as error:
            result=dict(id=request.get('id') if 'request' in locals() else None,error=repr(error))
        print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)

if __name__=='__main__':main()
