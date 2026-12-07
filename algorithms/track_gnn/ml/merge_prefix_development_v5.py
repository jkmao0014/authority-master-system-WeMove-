"""Assemble reviewed development contrasts without mixing the quarantined pilots."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from physical_prefix_data_v1 import canonical, fingerprint

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'output/safe-prefix-batch/v3/d16a8af2429038da140087ccb7c7357e7977fe905c470df3110e244bbb7c1329'

def main():
    new=Path(sys.argv[1]).resolve();read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();pins={}
    names=['states.inputs.jsonl','actions.inputs.jsonl','actions.labels.jsonl','policies.labels.jsonl','balanced.policies.labels.jsonl']
    joined={name:[] for name in names}
    for directory in (OLD,new):
        assert read(directory/'summary.json')['passed'] and read(directory/'assembly-audit.json')['passed']
        for name in [*names,'summary.json','assembly-audit.json','execution-protocol.json']:
            path=directory/name;pins[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
            if name in joined:joined[name]+=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
    states=joined['states.inputs.jsonl'];actions=joined['actions.inputs.jsonl'];labels=joined['actions.labels.jsonl']
    state_map={s['stateId']:s for s in states};assert len(state_map)==len(states)
    assert len({a['actionId'] for a in actions})==len(actions)==len(labels)
    assert {a['actionId'] for a in actions}=={a['actionId'] for a in labels}
    components={r:set() for r in ('fit','internal-development')}
    for s in states:
        assert fingerprint(s['input'])==s['stateId'];components[s['role']].update(s['componentIds'])
    assert not components['fit']&components['internal-development']
    for a in actions:
        assert a['role']==state_map[a['stateId']]['role']
        assert a['actionId']==fingerprint(dict(stateId=a['stateId'],action=a['input']))
    for y in labels:
        assert y['nonterminalDeadEndLabel'] is None and not y['terminalClassificationMask'] and not y['nonterminalTimeRegressionMask']
    policies=joined['balanced.policies.labels.jsonl']
    assert len(policies)==len(states)==len({p['stateId'] for p in policies})
    for p in policies:assert p['role']==state_map[p['stateId']]['role']
    protocol=dict(version='reviewed-prefix-development-merge-v5',sourcePins=pins,assemblerSHA256=sha(Path(__file__)),
        quarantinedPilotsIncluded=False,trainingAdmission=False,independentAcceptance=False,
        semantics='best witnessed successful full-route time; fixed role-safe proposal; no global action value')
    out=ROOT/'output/prefix-development-merge/v5'/fingerprint(protocol);out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.json').write_text(canonical(protocol)+'\n',encoding='utf-8')
    for name,rows in joined.items():(out/name).write_text(''.join(canonical(r)+'\n' for r in rows),encoding='utf-8')
    result=dict(passed=True,states=len(states),actions=len(actions),
        equallyFilledKnownPhysicsSlots=dict(prefixes=sum(p['pairMask'] for p in policies),pairs=sum(len(p['successfulObservedPreferences']) for p in policies)),
        roles={r:dict(states=sum(s['role']==r for s in states),rankingPrefixes=sum(p['role']==r and p['pairMask'] for p in policies),
            pairs=sum(len(p['successfulObservedPreferences']) for p in policies if p['role']==r)) for r in components},
        trainingAdmission=False,optimizerSteps=0,platformModelChanged=False)
    (out/'summary.json').write_text(canonical(result)+'\n',encoding='utf-8')
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    (out/'review-manifest.json').write_text(canonical(dict(files=files,passed=True))+'\n',encoding='utf-8')
    print(canonical(dict(directory=str(out),**result)))

if __name__=='__main__':main()
