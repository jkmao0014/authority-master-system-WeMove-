"""Static native outlet alternatives and planned approach context at 11.glb visits.

Never reads a trace, label, measured speed, dataset role or model prediction.
Existing v3 legality checks and stock masking remain in force.
"""
import functools,hashlib,json,math
from pathlib import Path
from platform_candidate_graph_v3 import graph_from_row as _v3,fit_vocabulary
from platform_ordered_graph_v2 import assert_static,finite
ROOT=Path(__file__).resolve().parents[1]
VERSION='platform-drop-context-graph-v4'
CATALOG='assets/vendor/wemove-physics/v2/export-catalog.json'
CATALOG_SHA256='e3a2d9635d7471c901e2e4c23334de12f05439d184be90ccb3a12366621282d7'
PORT_FEATURES=['hasNativeOutputFace','faceOpeningCountOver8','chosenClearanceCells','chosenCenterDistanceCells',
    'alternativeCountOver8','highestAlternativeDeltaCells','lowestAlternativeDeltaCells','hasUsableHigherOpening']
PREFIX_FEATURES=['priorVisitCountOver40','priorPlannedChordLengthOver40','chordSinceLastFlightOver20',
    'plannedHeightLossOver4','priorTurnsOver40','priorFlightsOver3','priorModel2Fraction','priorModel3Fraction',
    'priorModel4Fraction','priorCurveModelFraction','startModel2','startModel4','previousModel2','previousModel3',
    'previousModel4','previousModel11','previousOtherModel','previous2Model2','previous2Model3','previous2Model4']
NODE_FEATURES=29+len(PORT_FEATURES)+len(PREFIX_FEATURES)

@functools.lru_cache(maxsize=1)
def native_drop_model():
    b=(ROOT/CATALOG).read_bytes()
    if hashlib.sha256(b).hexdigest()!=CATALOG_SHA256:raise ValueError('native port catalog changed')
    return next(m for m in json.loads(b)['models'] if m['id']=='edited/11')

def rotate(v,angle):
    c=math.cos(angle);s=math.sin(angle)
    return (v[0]*c-v[1]*s,v[0]*s+v[1]*c,v[2])

def outlet_features(s,visit,entity):
    """Opening centers use the same basis and pose as WemoveSchemeExport.js."""
    model=native_drop_model();direction=((1,0,0),(0,-1,0),(-1,0,0),(0,1,0))[visit['outputDir']]
    center=((entity['col']+.5)*.048,-(entity['row']+.5)*.048,(entity['layer']+.5)*.048)
    radius=s['physics']['radiusCells']*.048;o=visit['output']
    planned=(o['x']*.048,-o['z']*.048,(o['y']+s['physics']['radiusCells'])*.048)
    openings=[]
    for p in model['ports']:
        normal=rotate(p['normal'],entity['rotation'])
        if sum(a*b for a,b in zip(normal,direction))<=.999:continue
        position=tuple(a+b for a,b in zip(rotate(p['position_m'],entity['rotation']),center))
        openings.append(dict(id=p['id'],position=position,clearance=p['clearance_m'],distance=math.dist(position,planned)))
    if not openings:raise ValueError('declared 11 outlet has no native face opening')
    chosen=min(openings,key=lambda p:(p['distance'],p['id']));alternatives=[p for p in openings if p is not chosen]
    deltas=[(p['position'][2]-chosen['position'][2])/.048 for p in alternatives]
    result=[1.,len(openings)/8,chosen['clearance']/.048,chosen['distance']/.048,len(alternatives)/8,
        max([0.]+deltas),min([0.]+deltas),float(any(p['position'][2]>chosen['position'][2]+1e-9 and p['clearance']>=radius+.0005 for p in alternatives))]
    # Suppress irrelevant arithmetic dust from rigid quarter-turn/translation transforms.
    return [round(x,12) for x in result]

def static_drop_contexts(s):
    assert_static(s);finite(s)
    entities={e['instanceId']:e for e in s['entities']};visits=s['visits'];contexts={}
    counts={};chord=0.;since_flight=0.;turns=0;flights=0
    for i,v in enumerate(visits):
        if v['modelName']=='11.glb' and v['output'] is not None:
            last=visits[i-1]['modelName'] if i else None;last2=visits[i-2]['modelName'] if i>=2 else None;den=max(1,i)
            prefix=[i/40,chord/40,since_flight/20,(visits[0]['input']['y']-v['input']['y'])/4,turns/40,flights/3,
                counts.get('2.glb',0)/den,counts.get('3.glb',0)/den,counts.get('4.glb',0)/den,
                sum(counts.get(f'{m}.glb',0) for m in range(5,11))/den,float(visits[0]['modelName']=='2.glb'),float(visits[0]['modelName']=='4.glb'),
                float(last=='2.glb'),float(last=='3.glb'),float(last=='4.glb'),float(last=='11.glb'),
                float(last is not None and last not in ('2.glb','3.glb','4.glb','11.glb')),
                float(last2=='2.glb'),float(last2=='3.glb'),float(last2=='4.glb')]
            contexts[i]=outlet_features(s,v,entities[v['instanceId']])+[round(x,12) for x in prefix]
        counts[v['modelName']]=counts.get(v['modelName'],0)+1
        if v['output'] is not None:
            distance=math.dist(tuple(v['input'][k] for k in ('x','y','z')),tuple(v['output'][k] for k in ('x','y','z')))
            chord+=distance;since_flight+=distance;turns+=v['inputDir']!=v['outputDir']
        if i<len(s['transitions']):
            t=s['transitions'][i];n=visits[i+1];gap=math.dist(tuple(v['output'][k] for k in ('x','y','z')),tuple(n['input'][k] for k in ('x','y','z')))
            chord+=gap;since_flight+=gap
            if t['requireAirborneThenReceiverContact']:flights+=1;since_flight=0.
    return contexts

def graph_from_row(row,registry):
    graph=_v3(row,registry);contexts=static_drop_contexts(row['static']);offset=graph['entityCount']
    for i,raw in enumerate(graph['nodeRaw']):raw.extend(contexts.get(i-offset,[0.]*(NODE_FEATURES-29)))
    graph['dropContextMask']=[i>=offset and i-offset in contexts for i in range(len(graph['nodeRaw']))]
    graph['tensorVersion']=VERSION;graph['contextFeatures']=PORT_FEATURES+PREFIX_FEATURES
    if any(len(r)!=NODE_FEATURES for r in graph['nodeRaw']):raise ValueError('drop context dimensions')
    finite(graph);return graph
