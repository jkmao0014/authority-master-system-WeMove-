"""Separate fixed .85 m/s feature protocol; same catalog, stock and graph architecture as v1."""
import math
from collections import Counter
from physical_prefix_data_v1 import canonical,numeric,assert_input,construction,PHYSICS

VERSION='rendered-kit16-v085-action-features-v1'
MODELS=['1.glb']+[str(i)+'.glb' for i in range(2,13)]+['MK.glb']

def remaining(task,entities):
    supports=construction(entities);used=Counter(e['modelName'] for e in entities+supports)
    result={m:task['inventory'].get(m,0)-used[m] for m in MODELS}
    if any(n<0 for n in result.values()) or len(entities)+len(supports)>16:raise ValueError('kit stock overflow')
    return supports,result

def graph_from_decision(state,action):
    assert_input(state);assert_input(action);task=state['task'];stock=task['inventory']
    if set(stock)!=set(MODELS) or sum(stock.values())!=16 or stock['1.glb']!=1 or stock['MK.glb']!=1:raise ValueError('expected original 16-body kit')
    if any(not isinstance(v,int) or v<0 for v in stock.values()):raise ValueError('invalid stock')
    for k,v in {'gravityCells':-9.81/.048,'initialSpeedCells':.85/.048,'friction':.2,'restitution':.05,'timeStep':1/240}.items():
        if abs(task['physics'][k]-v)>5e-8:raise ValueError('changed physics')
    if action['transition']['type']!='measured-port-contact' or action['transition']['requireAirborneThenReceiverContact']:raise ValueError('flight is outside kit training')
    if any(t['type']!='measured-port-contact' or t['requireAirborneThenReceiverContact'] for t in state['transitions']):raise ValueError('flight prefix')
    _,before=remaining(task,state['placed'])
    if before!=state['remainingInventory']:raise ValueError('remaining stock mismatch')
    placed=state['placed'].copy()
    if action['kind']=='place-new-entity':placed.append(action['entity'])
    elif action['kind']!='reuse-existing-channel' or action['entity'] not in placed:raise ValueError('reuse pose mismatch')
    supports,after=remaining(task,placed);entities=placed+supports
    if len({e['id'] for e in entities})!=len(entities):raise ValueError('duplicate entity ID')
    entity_map={e['id']:i for i,e in enumerate(entities)}
    visits=state['visits']+[action['visit']];links=state['transitions']+[action['transition']]
    nodes=[];models=[];edges=[];types=[];attrs=[]
    def node(e,v,kind):
        p=v['input'] if v else dict(x=0,y=0,z=0);q=(v['output'] if v else None) or dict(x=0,y=0,z=0);r=e['rotationQuarter']*math.pi/2
        return [int(kind==k) for k in range(3)]+[e[k] for k in ('col','row','layer')]+[math.cos(r),math.sin(r)]+[p[k] for k in ('x','y','z')]+[q[k] for k in ('x','y','z')]+[int(bool(v and v['output']))]+[int(v is not None and v['inputDir']==d) for d in range(4)]+[int(v is not None and v['outputDir']==d) for d in range(4)]+[int(bool(v and v['terminal']))]
    for e in entities:nodes.append(node(e,None,0));models.append(e['modelName'])
    def edge(i,j,typ,candidate=False):
        delta=[nodes[j][k]-nodes[i][k] for k in (3,4,5)];edges.append([i,j]);types.append(typ);attrs.append(delta+[math.sqrt(sum(v*v for v in delta)),int(candidate)])
    for i,v in enumerate(visits):
        e=entities[entity_map[v['entityId']]];at=len(nodes);nodes.append(node(e,v,2 if i==len(visits)-1 else 1));models.append(e['modelName'])
        ei=entity_map[v['entityId']];edge(ei,at,'entity-to-channel',i==len(visits)-1);edge(at,ei,'channel-to-entity',i==len(visits)-1)
        if i:edge(at-1,at,'sequence-'+links[i-1]['type'],i==len(visits)-1);edge(at,at-1,'reverse-sequence-'+links[i-1]['type'],i==len(visits)-1)
    for i,a in enumerate(entities):
        for j,b in enumerate(entities):
            if i!=j and sum(abs(a[k]-b[k]) for k in ('col','row','layer'))==1:edge(i,j,'entity-adjacency')
    global_raw=[task['workspace'][k] for k in ('cols','rows','layers')]+[task['targetFunctionalEntities'],len(state['placed']),len(state['visits']),state['remainingFunctionalEntities']]+[task['releasePosition'][k] for k in ('x','y','z')]+[task['physics'][k] for k in PHYSICS]+[stock[m] for m in MODELS]+[before[m] for m in MODELS]+[after[m] for m in MODELS]
    if any(m not in MODELS for m in models) or any(len(x)!=24 for x in nodes) or len(global_raw)!=66:raise ValueError('feature dimensions')
    if any(not math.isfinite(v) for xs in nodes+attrs+[global_raw] for v in xs):raise ValueError('nonfinite features')
    return dict(nodeRaw=nodes,nodeModels=models,edgeIndex=edges,edgeTypes=types,edgeRaw=attrs,globalRaw=global_raw,candidateChannelNode=len(nodes)-1,
        entityNodes=len(entities),prefixVisits=len(state['visits']),version=VERSION)

