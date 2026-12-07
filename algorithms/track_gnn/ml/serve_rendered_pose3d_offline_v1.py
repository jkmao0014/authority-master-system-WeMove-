"""Private JSONL inference process for bounded offline search; no web listener."""
import json
import os
import sys
from pathlib import Path
import torch
from rendered_pose3d_features_v1 import graph_from_route, graph_from_decision, VERSION
from rendered_pose3d_gnn_v1 import Pose3DGNN, tensor_graph, batch_graphs, decoded, MODEL_VERSION
from train_rendered_pose3d_v1 import read, sha
from rendered_pose3d_candidate_graph_v1 import VERSION as CANDIDATE_VERSION, candidate_views


def main():
    directory=Path(sys.argv[1]).resolve()
    manifest=read(directory/'review-manifest.json')
    for f,h in manifest['files'].items():
        assert sha(directory/f)==h,f
    protocol=read(directory/'protocol.json')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    nets=[]
    for seed in protocol['spec']['seeds']:
        ck=torch.load(directory/str(seed)/'model.pt',weights_only=True)
        assert ck['modelVersion']==MODEL_VERSION and ck['featureVersion']==VERSION
        assert ck['protocolSHA256']==sha(directory/'protocol.json')
        net=Pose3DGNN(hidden=ck['spec']['hidden'],rounds=ck['spec']['rounds'])
        net.load_state_dict(ck['state_dict']);net.eval();nets.append(net)
    serve(nets)


def serve(nets):
    shared = os.environ.get('WEMOVE_CANDIDATE_GRAPH') == '1'
    print(json.dumps(dict(ready=True,modelVersion=MODEL_VERSION,members=len(nets),
                          candidateGraphVersion=CANDIDATE_VERSION if shared else None)),flush=True)
    for line in sys.stdin:
        req = None
        try:
            req=json.loads(line)
            assert set(req)=={'id','items'} and 0<len(req['items'])<=(4096 if shared else 512)
            for item in req['items']:
                assert set(item)=={'kind','input'} and item['kind'] in ('route','action')
            stats = None
            if shared:
                views, stats = candidate_views(req['items'])
            else:
                views = [graph_from_route(item['input']) if item['kind']=='route' else
                         graph_from_decision(**item['input']) for item in req['items']]
            outputs = [[] for _ in nets]
            with torch.no_grad():
                for start in range(0, len(views), 512):
                    batch = batch_graphs([tensor_graph(g) for g in views[start:start+512]])
                    for net, parts in zip(nets, outputs):
                        parts.append(decoded(net(batch)))
            outputs = [{key: torch.cat([part[key] for part in parts]) for key in parts[0]} for parts in outputs]
            result=[]
            for i,item in enumerate(req['items']):
                prefix='route' if item['kind']=='route' else 'action'
                timekey='routeMovingTime_s' if prefix=='route' else 'actionWitnessMovingTime_s'
                probability=sum(float(d[prefix+'Probability'][i]) for d in outputs)/len(outputs)
                moving_time=sum(float(d[timekey][i]) for d in outputs)/len(outputs)
                result.append(dict(probability=probability,movingTime_s=moving_time,score=probability*moving_time))
            payload = dict(id=req['id'],results=result)
            if stats is not None:
                payload['candidateGraph'] = stats
            print(json.dumps(payload,allow_nan=False),flush=True)
        except Exception as error:
            print(json.dumps(dict(id=req.get('id') if isinstance(req,dict) else None,error=str(error))),flush=True)


if __name__=='__main__':
    main()
