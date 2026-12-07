"""Frozen F6-D completion inference. No training and no independent-test labels."""
import json
import sys
import torch
from train_ideal_prefix_feasibility import CompletionModel, OUTPUT, encode_record
from ideal_motion_graph_v1 import read_json, sha256_file, collate, set_seed


def main():
    set_seed(20261101)
    for name, expected in read_json(OUTPUT/'manifest.json')['files'].items():
        if sha256_file(OUTPUT/name) != expected: raise ValueError(f'frozen-hash-mismatch:{name}')
    prereg = read_json(OUTPUT/'preregistration.json')
    root = OUTPUT.parents[3]
    for name, key in [('ml/train_ideal_prefix_feasibility.py', 'scriptSha256'),
        ('ml/train_ideal_prefix_gnn.py', 'encoderSha256'), ('ml/ideal_motion_graph_v1.py', 'architectureSha256')]:
        if sha256_file(root/name) != prereg[key]: raise ValueError(f'frozen-code-mismatch:{name}')
    report = read_json(OUTPUT/'report.json')
    selections = {'gnn': report['selectedGnn'], 'mlp': report['selectedMlp']}
    models = {}
    with (OUTPUT/'graphs.jsonl').open(encoding='utf-8') as handle:
        warmup = next(json.loads(line) for line in handle if json.loads(line)['split']=='train')
    for kind, selection in selections.items():
        if sha256_file(OUTPUT/selection['checkpoint']) != selection['sha256']: raise ValueError('checkpoint-hash-mismatch')
        checkpoint = torch.load(OUTPUT/selection['checkpoint'], map_location='cpu', weights_only=False)
        model = CompletionModel(kind); model.load_state_dict(checkpoint['state']); model.eval()
        with torch.no_grad(): model(collate([warmup]))
        models[kind] = model
    print(json.dumps({'ready': True, 'frozenModels': selections}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('method') == 'stop': break
        rows = [encode_record(dict(pair, feasibilityLabel=None, feasibilityMask=False,
            completionStatus='unlabeled-inference', split='inference', taskId='', taskFamilyId=''))
            for pair in request['rows']]
        with torch.no_grad():
            values = [float(value) for start in range(0, len(rows), 128)
                for value in torch.sigmoid(models[request['method']](collate(rows[start:start+128])))]
        if not all(0 <= value <= 1 for value in values): raise ValueError('invalid-inference-probability')
        print(json.dumps({'probabilities': values}, allow_nan=False), flush=True)


if __name__ == '__main__': main()
