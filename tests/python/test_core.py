import json,subprocess,hashlib,copy
import pytest
from wemove_codes import RULE,create,decode,encode,block_ref,CodeError,legacy_decode,pack_pair,canonical,parse_syntax
from wemove.domain import validate_structure,validate_assembly
from wemove.seed import structure_demo
from wemove.contracts import PoseSE3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.parametrize('body',['full','three_quarter','half'])
@pytest.mark.parametrize('pair',RULE['allowed_pairs'])
def test_python_roundtrip(body,pair):
    spec=create(body,[pair]);code=encode(spec)
    assert decode(code)==spec and int(code)%97==1 and len(code)==22

def test_cross_language_codes_and_hashes():
    script="const{WCode:C}=require('./packages/compiled/core.cjs');console.log(JSON.stringify(C.bodies.flatMap(b=>C.RULE.allowed_pairs.map(p=>{const s=C.create(b,[p]);return {spec:s,ref:C.blockRef(s)}}))))"
    rows=json.loads(subprocess.check_output(['node','-e',script],cwd=ROOT))
    for row in rows:assert block_ref(row['spec'])==row['ref']

def test_invalid_checksum():
    code=encode(create());bad=code[:-2]+'00'
    with pytest.raises(CodeError):decode(bad)

def test_decimal_must_remain_string():
    with pytest.raises(CodeError):decode(int(encode(create())))

def test_duplicate_and_unknown_rules():
    for s in [create('full',[[4,5],[4,5]]),{**create(),'rule_pack_id':'900001'},{**create(),'rule_pack_sha256':'bad'}]:
        with pytest.raises(CodeError):encode(s)

@pytest.mark.parametrize('scheme,value,rep,rule,body,profile',[
('track_custom64_v0','y1F','custom64_chars',None,'full','000'),
('track_custom64_v0','y1F','custom64_chars','900101','full','000'),
('basic6_v0','K','custom64_chars','900101','full','000')])
def test_legacy_missing_context_or_assets_never_guessed(scheme,value,rep,rule,body,profile):
    with pytest.raises(CodeError):legacy_decode(scheme,value,rep,rule,body,profile)

def test_structure_consistency_and_size():
    s=structure_demo(100);assert validate_structure(s)==s;assert len(json.dumps(s).encode())<65536

@pytest.mark.parametrize('mutation',['hash','dependency','pose','duplicate','embedded','order'])
def test_structure_invalid_import(mutation):
    s=structure_demo()
    if mutation=='hash':s['definitions']['d0']['definition_hash']='x'
    if mutation=='dependency':s['rule_dependencies']=[]
    if mutation=='pose':s['instances'][0]['quaternion_xyzw']=[0,0,0,0]
    if mutation=='duplicate':s['instances'][1]['assembly_instance_id']='i1'
    if mutation=='embedded':s['vertices']=[0,0,0]
    if mutation=='order':s['build_order']=['i1']
    with pytest.raises(CodeError):validate_structure(s)

def test_pose_nan_nonunit_rejected():
    for pos,q in [([float('nan'),0,0],[0,0,0,1]),([0,0,0],[0,0,0,2])]:
        with pytest.raises(Exception):PoseSE3(frame_id='world',child_frame_id='b',position_m=pos,quaternion_xyzw=q)

def test_collision_checks_do_not_fake_physics():
    result=validate_assembly(structure_demo());assert result['checks']['marble_dynamics']=='not_run'
    s=structure_demo();s['instances'][1]['position_m']=s['instances'][0]['position_m'];assert not validate_assembly(s)['valid']
