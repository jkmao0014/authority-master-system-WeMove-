"""Static construction-state/action records and witnessed, non-optimal supervision.

No simulator, model, optimizer, future layout, or outcome is consulted by inputs().
"""
import hashlib
import json
import math
from collections import Counter, defaultdict

VERSION='physical-prefix-action-v1'
MODELS=['1.glb']+[str(i)+'.glb' for i in range(2,12)]+['MK.glb']
ENVIRONMENT='029fbbc367db84f0372fdf96cc81f55923120093947e3adf3e633957f08bf914'
PHYSICS=['cellSize','gravityCells','initialSpeedCells','friction','restitution','radiusCells','mass',
         'linearDamping','angularDamping','timeStep','maxTime','stallWait','speedThreshold',
         'gateHorizontalTolerance','gateHeightTolerance','captureRadius','captureHeightTolerance']
FORBIDDEN={'label','labels','prediction','predictions','evaluation','observation','trajectory','record','results',
           'captureLabel','successfulEffectiveMotionTime_s','bestObservedFullRouteTime_s','status','componentId','candidateId'}


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def numeric(value):
    if value is None:return None
    if isinstance(value,dict):return {k:numeric(v) for k,v in value.items()}
    if isinstance(value,list):return [numeric(v) for v in value]
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('nonfinite input')
        return round(value,8) or 0.
    return value


def assert_input(value):
    if isinstance(value,dict):
        if FORBIDDEN.intersection(value):raise ValueError('target/identity field inside input')
        for v in value.values():assert_input(v)
    elif isinstance(value,list):
        for v in value:assert_input(v)


def entity(raw,name):
    return dict(id=name,modelName=raw['modelName'],col=raw['col'],row=raw['row'],layer=raw['layer'],
                rotationQuarter=int(round(raw['rotation']/(math.pi/2)))%4)


def visit(raw,name):
    # Physical ports and travel directions describe the known channel. Source IDs
    # and arbitrary generator-specific mode/physicalChannel names are excluded.
    return numeric(dict(entityId=name,modelName=raw['modelName'],input=raw['input'],output=raw['output'],
        inputDir=raw['inputDir'],outputDir=raw['outputDir'],terminal=bool(raw['terminal'])))


def transition(raw):
    return numeric({k:raw[k] for k in ('type','requireAirborneThenReceiverContact','flightRegion')})


def construction(functional):
    occupied={(e['col'],e['row'],e['layer']) for e in functional}
    if len(occupied)!=len(functional):raise ValueError('functional collision')
    supports=[]
    for e in functional:
        for layer in range(e['layer']):
            cell=(e['col'],e['row'],layer)
            if cell in occupied:continue
            occupied.add(cell)
            supports.append(dict(id='s%d,%d,%d'%cell,modelName='1.glb',col=cell[0],row=cell[1],layer=layer,rotationQuarter=0))
    return sorted(supports,key=lambda e:(e['col'],e['row'],e['layer']))


def remaining(task,functional,supports):
    used=Counter(e['modelName'] for e in functional+supports)
    result={m:task['inventory'].get(m,0)-used[m] for m in MODELS}
    if any(v<0 for v in result.values()):raise ValueError('prefix stock overflow')
    if len(functional)+len(supports)>100:raise ValueError('prefix body ceiling')
    return result


def task_input(row):
    s=row['static']
    if row['environmentHash']!=ENVIRONMENT:raise ValueError('wrong environment')
    physics=s['physics']
    expected={'gravityCells':-9.81/.048,'initialSpeedCells':.75/.048,'friction':.2,'restitution':.05,'timeStep':1/240}
    if any(not math.isclose(physics[k],v,rel_tol=1e-12) for k,v in expected.items()):raise ValueError('wrong physics')
    return numeric(dict(environmentHash=ENVIRONMENT,workspace=s['workspace'],inventory={m:s['inventory'].get(m,0) for m in MODELS},
        targetFunctionalEntities=sum(e['modelName']!='1.glb' for e in s['entities']),
        releasePosition=s['initialPosition'],physics={k:physics[k] for k in PHYSICS}))


def inputs(row):
    """Yield every observed decision AFTER the first channel, BEFORE next action.

    task.target is the declared exact block-count condition reconstructed from
    the static route. It is not the unknown optimum or a measured outcome.
    """
    s=row['static'];task=task_input(row);source={e['instanceId']:e for e in s['entities'] if e['modelName']!='1.glb'}
    names={};placed=[];visits=[];transitions=[]
    for index,raw in enumerate(s['visits']):
        sid=raw['instanceId'];new=sid not in names
        if new:names[sid]='e'+str(len(names))
        e=entity(source[sid],names[sid]);v=visit(raw,names[sid])
        if index:
            supports=construction(placed)
            state=dict(task=task,placed=placed.copy(),supports=supports,visits=visits.copy(),transitions=transitions.copy(),
                remainingInventory=remaining(task,placed,supports),remainingFunctionalEntities=task['targetFunctionalEntities']-len(placed))
            action=dict(kind='place-new-entity' if new else 'reuse-existing-channel',entity=e,visit=v,
                transition=transition(s['transitions'][index-1]))
            assert_input(state);assert_input(action)
            state_id=fingerprint(state);action_id=fingerprint(dict(stateId=state_id,action=action))
            yield dict(stateId=state_id,actionId=action_id,state=state,action=action,sourceVisitIndex=index,
                terminal=bool(raw['terminal']))
        if new:placed.append(e)
        if index:transitions.append(transition(s['transitions'][index-1]))
        visits.append(v)


def witnessed_targets(action_id,terminal,witnesses):
    successes=[w for w in witnesses if w['status']=='success'];known=[w for w in witnesses if w['status'] in ('success','failure')]
    if terminal and len({w['status'] for w in known})>1:raise ValueError('contradictory completed decision outcomes')
    values=[w['successfulEffectiveMotionTime_s'] for w in successes]
    if terminal and values and max(values)-min(values)>1/240+1e-8:raise ValueError('completed decision time disagreement')
    return dict(actionId=action_id,terminal=terminal,sources=len(witnesses),successWitnesses=len(successes),
        failedCompletionWitnesses=sum(w['status']=='failure' for w in witnesses),
        unknownCompletionWitnesses=sum(w['status'] not in ('success','failure') for w in witnesses),
        witnessedCompletable=1 if successes else None,witnessMask=bool(successes),
        bestObservedFullRouteTime_s=max(values) if values else None,
        terminalClassificationMask=terminal and bool(known),
        terminalCaptureLabel=int(bool(successes)) if terminal and known else None,
        terminalTimeRegressionMask=terminal and bool(successes),
        terminalSuccessfulTime_s=sum(values)/len(values) if terminal and successes else None,
        nonterminalInfeasibilityLabel=None,nonterminalTimeRegressionMask=False,
        semantics='successful suffix witnesses and observed full-route time lower bound; not optimal future value or remaining time')


def policy_group(state_id,targets):
    candidates=sorted(targets,key=lambda y:y['actionId']);positive=[y for y in candidates if y['witnessMask']]
    pairs=[]
    for i,a in enumerate(positive):
        for b in positive[i+1:]:
            delta=a['bestObservedFullRouteTime_s']-b['bestObservedFullRouteTime_s']
            if abs(delta)>.05:pairs.append([a['actionId'],b['actionId']] if delta>0 else [b['actionId'],a['actionId']])
    return dict(stateId=state_id,observedActionIds=[y['actionId'] for y in candidates],
        successfulActionIds=[y['actionId'] for y in positive],successfulObservedPreferences=pairs,
        pairMask=bool(pairs),allLegalActionsEnumerated=False,
        failedOnlyActionsAreInfeasible=False,optimalActionKnown=False,
        semantics='rank recorded successful continuations only; unobserved alternatives remain unknown')


NODE_DIM=24
EDGE_DIM=5


def graph_from_decision(state,action):
    """Raw action-conditioned graph, with no training statistics or future suffix.

    Categorical model names are intentionally strings until a fit-only vocabulary
    is built in a later training stage. Source/role/component IDs are not features.
    """
    assert_input(state);assert_input(action)
    placed=state['placed'].copy()
    if action['kind']=='place-new-entity':placed.append(action['entity'])
    elif action['entity'] not in placed:raise ValueError('reuse pose mismatch')
    supports=construction(placed);after=remaining(state['task'],placed,supports)
    entities=placed+supports;entity_map={e['id']:i for i,e in enumerate(entities)}
    visits=state['visits']+[action['visit']];links=state['transitions']+[action['transition']]
    nodes=[];models=[];edges=[];types=[];attrs=[]
    def node(e,v,kind):
        p=v['input'] if v else dict(x=0,y=0,z=0);q=(v['output'] if v else None) or dict(x=0,y=0,z=0)
        r=e['rotationQuarter']*math.pi/2
        return [int(kind==k) for k in range(3)]+[e[k] for k in ('col','row','layer')]+[math.cos(r),math.sin(r)]+[p[k] for k in ('x','y','z')]+[q[k] for k in ('x','y','z')]+[int(bool(v and v['output']))]+[int(v is not None and v['inputDir']==d) for d in range(4)]+[int(v is not None and v['outputDir']==d) for d in range(4)]+[int(bool(v and v['terminal']))]
    for e in entities:nodes.append(node(e,None,0));models.append(e['modelName'])
    def edge(i,j,typ,candidate=False):
        a,b=nodes[i],nodes[j];delta=[b[k]-a[k] for k in (3,4,5)]
        edges.append([i,j]);types.append(typ);attrs.append(delta+[math.sqrt(sum(v*v for v in delta)),int(candidate)])
    for i,v in enumerate(visits):
        e=entities[entity_map[v['entityId']]];at=len(nodes);nodes.append(node(e,v,2 if i==len(visits)-1 else 1));models.append(e['modelName'])
        ei=entity_map[v['entityId']];edge(ei,at,'entity-to-channel',i==len(visits)-1);edge(at,ei,'channel-to-entity',i==len(visits)-1)
        if i:
            typ='sequence-'+links[i-1]['type'];edge(at-1,at,typ,i==len(visits)-1);edge(at,at-1,'reverse-'+typ,i==len(visits)-1)
    for i,a in enumerate(entities):
        for j,b in enumerate(entities):
            if i!=j and sum(abs(a[k]-b[k]) for k in ('col','row','layer'))==1:edge(i,j,'entity-adjacency')
    t=state['task'];global_raw=[t['workspace'][k] for k in ('cols','rows','layers')]+[t['targetFunctionalEntities'],len(state['placed']),len(state['visits']),state['remainingFunctionalEntities']]+[t['releasePosition'][k] for k in ('x','y','z')]+[t['physics'][k] for k in PHYSICS]+[t['inventory'][m] for m in MODELS]+[state['remainingInventory'][m] for m in MODELS]+[after[m] for m in MODELS]
    if any(len(x)!=NODE_DIM for x in nodes) or any(len(x)!=EDGE_DIM for x in attrs):raise ValueError('graph dimensions')
    if any(not math.isfinite(v) for xs in nodes+attrs+[global_raw] for v in xs):raise ValueError('graph nonfinite')
    return dict(nodeRaw=nodes,nodeModels=models,edgeIndex=edges,edgeTypes=types,edgeRaw=attrs,globalRaw=global_raw,
        candidateChannelNode=len(nodes)-1,entityNodes=len(entities),prefixVisits=len(state['visits']),version=VERSION)
