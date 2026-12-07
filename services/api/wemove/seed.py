from sqlalchemy import select
from .db import Session,Resource,dump,uid
from wemove_codes import RULE,create,block_ref,encode

def structure_demo(count=3):
    specs=[create('full',[[4,5]]),create('full',[[4,7]]),create('full',[[0,1]])]
    return {'schema_version':'wemove-structure@1','world_frame':'world','unit':'m','rule_dependencies':[{'code':RULE['code'],'sha256':RULE['sha256']}],'definitions':{'d'+str(i):block_ref(s) for i,s in enumerate(specs)},'instances':[{'assembly_instance_id':'i'+str(i+1),'definition_ref':'d'+str(i%3),'position_m':[((i%10)-(1 if count==3 else 4))*.048,(i//10)*.048,.024],'quaternion_xyzw':[0,0,0,1],'material_version_id':'wood-oak@1'} for i in range(count)],'connections':[],'build_order':['i'+str(i+1) for i in range(count)]}
def seed():
    with Session.begin() as db:
        existing=db.scalar(select(Resource).where(Resource.kind=='projects'))
        if existing:return dump(existing)
        p=Resource(kind='projects',name='轨道积木 · 具身闭环实验',status='active',data={'description':'从数字定义到实体搭建的可复现实验。当前使用独立演示规则与 Mock 算法。','coordinate':'Z-up · 米 · xyzw','execution_mode':'mock'});db.add(p);db.flush()
        db.add(Resource(kind='rule-packs',name=RULE['name'],status='published',data=RULE))
        defs=[('表面直轨',create()),('表面转弯轨',create('full',[[4,7]])),('内部直孔',create('full',[[0,1]])),('十字表面轨',create('full',[[4,5],[6,7]])),('竖直通孔',create('full',[[10,11]])),('斜向表面轨',create('full',[[8,9]])),('半高直轨',create('half')),('3/4 高转弯轨',create('three_quarter',[[4,7]])),('无切削基础块',create('full',[]))]
        for i,(name,spec) in enumerate(defs):db.add(Resource(kind='block-definitions',project_id=p.id,name=name,status='draft',data={'spec':spec,**block_ref(spec),'source_kind':'procedural_demo','geometry_status':'not_generated','physical_profile_version':'demo-unmeasured@1','material':'walnut' if i==2 else 'oak'}))
        db.add(Resource(kind='structures',project_id=p.id,name='三块起步结构',status='draft',data=structure_demo()))
        for kind,name in [('recognition_2d','二维积木识别'),('pose_grasp','三维定位与抓取'),('assembly','虚拟搭建')]:db.add(Resource(kind='benchmarks',project_id=p.id,name=name,status='published',data={'benchmark_type':kind,'version':'1.0.0','execution_mode':'mock','dataset_version':'demo-synthetic@1'}))
        db.add(Resource(kind='dataset-versions',project_id=p.id,name='合成演示数据集',status='published',data={'version':'demo-synthetic@1','source':'synthetic','split_dimensions':['texture'],'real_data':False}))
        db.add(Resource(kind='algorithm-versions',name='确定性 Mock Provider',status='active',data={'algorithm_version_id':'mock@1.0','provider_type':'python_local','execution_mode':'mock','version':'1.0.0'}))
        return dump(p)
if __name__=='__main__':
    from .db import init
    init();print(seed())
