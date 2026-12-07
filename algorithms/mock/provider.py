from __future__ import annotations
from abc import ABC,abstractmethod
from io import BytesIO
import json,math,random,platform,os
import httpx
from PIL import Image
from wemove_codes import RULE,decode,block_ref,create,canonical,sha256,CodeError
from wemove.contracts import JobInput,AlgorithmResult,PoseSE3
from wemove.domain import validate_structure,plan_for,validate_assembly

class Canceled(Exception):pass
class BaseAlgorithmProvider(ABC):
    @abstractmethod
    def metadata(self)->dict:...
    @abstractmethod
    def validate(self,request:JobInput)->None:...
    @abstractmethod
    def run(self,request:JobInput,context)->AlgorithmResult:...
    def health(self)->dict:return {'status':'ok'}

class DemoProvider(BaseAlgorithmProvider):
    def metadata(self):
        return {'algorithm_id':'wemove-demo','name':'确定性演示 Provider','version':'1.0.0','execution_mode':'mock','supported_rule_packs':[RULE['code']],'device':'cpu','capabilities':['cancel','failure_injection','seeded_outputs'],'schemas':'/openapi.json'}
    def validate(self,r):
        if r.algorithm_version_id not in ['mock@1.0','wemove-demo@1.0']:raise CodeError('UNSUPPORTED_ALGORITHM','此运行环境只注册了 Mock Provider；请勿将其标记为真实算法')
        if r.parameters.get('execution_mode')=='real':raise CodeError('REAL_EXECUTION_DISABLED','本版本不执行真实硬件动作')
        if r.job_type in ['assembly.plan','simulation.validate','structure.import','structure.export']:
            if 'structure' not in r.inputs:raise CodeError('MISSING_INPUT','请先选择或保存目标结构')
            validate_structure(r.inputs['structure'])
        if r.job_type in ['geometry.generate','texture.generate','model.texture_apply']:
            s=decode(r.inputs.get('geometry_code',block_ref(create())['geometry_code']))
            if len(s['features'])>8 and r.job_type=='geometry.generate':raise CodeError('GEOMETRY_BUDGET','演示几何生成限制为 8 个特征')
        if r.job_type=='texture.generate':
            if r.parameters.get('resolution',256) not in [128,256,512,1024]:raise CodeError('INVALID_RESOLUTION','允许 128、256、512、1024')
            if len(str(r.parameters.get('prompt','')))>2000:raise CodeError('PROMPT_LIMIT','提示词过长')
        if r.job_type=='grasp.plan' and not r.inputs.get('snapshot_id'):raise CodeError('MISSING_SNAPSHOT','抓取需要绑定感知快照')
        if r.job_type=='pose.estimate' and not r.inputs.get('snapshot_id'):raise CodeError('MISSING_SNAPSHOT','位姿估计需要感知快照')
    def run(self,r,ctx):
        self.validate(r);ctx.progress(10,'输入与版本校验完成')
        if r.parameters.get('inject_failure'):raise CodeError('MOCK_INJECTED_FAILURE','已按请求注入演示算法失败，可修正参数后重试')
        task=r.job_type
        if task=='geometry.generate':
            code=r.inputs.get('geometry_code',block_ref(create())['geometry_code']);profile=r.parameters.get('output_profile','standard');ctx.progress(25,'共享 TypeScript 几何进程执行 CSG 差集')
            base=os.getenv('GEOMETRY_URL','http://127.0.0.1:8011');headers={'X-Service-Token':os.getenv('SERVICE_TOKEN','')}
            with httpx.Client(timeout=90,trust_env=False) as client:
                response=client.post(base+'/generate',json={'geometry_code':code,'output_profile':profile},headers=headers);response.raise_for_status();manifest=response.json()
                content=client.get(base+manifest.pop('model_url'),headers=headers);content.raise_for_status()
            ctx.progress(80,'校验并保存 GLB 与端口')
            art=ctx.artifact(content.content,'model/gltf-binary','block.glb');manifest['display_model']=art;manifest['collision_model']={**art,'usage':'same-cut-mesh; no simplification'};manifest['block_ref']=block_ref(decode(code))
            res=ctx.resource('geometry-manifests',manifest['geometry_cache_key'],manifest,'published')
            return AlgorithmResult(execution_mode='simulation',outputs={'manifest':manifest,'manifest_id':res['id']},artifacts=[art],warnings=['演示 SDF 几何已实际计算；制造性、物理动力学与真机可达性未验收'])
        if task in ['texture.generate','model.texture_apply']:
            size=int(r.parameters.get('resolution',256));seed=r.seed;style=r.parameters.get('style','oak');rng=random.Random(seed)
            palette={'oak':(192,148,94),'walnut':(107,72,49),'birch':(220,199,155),'ceramic':(170,182,185),'lavender':(164,154,193)};base=palette.get(style,palette['oak']);phase=rng.random()*20
            pixels=[]
            for y in range(size):
                if y%32==0:ctx.progress(15+int(55*y/size),'按 seed 生成程序木纹（Mock，不是生成式 AI）')
                for x in range(size):
                    grain=math.sin(x*.12+math.sin(y*.025+phase)*2.8)+.32*math.sin(x*.63+y*.012+phase);noise=rng.random()-.5
                    v=grain*9+noise*7;pixels.append(tuple(max(0,min(255,int(c+v))) for c in base))
            image=Image.new('RGB',(size,size));image.putdata(pixels);buf=BytesIO();image.save(buf,format='PNG');art=ctx.artifact(buf.getvalue(),'image/png','base_color.png')
            spec=decode(r.inputs.get('geometry_code',block_ref(create())['geometry_code']));ref=block_ref(spec);meta={'seed':seed,'style':style,'prompt':r.parameters.get('prompt',''),'resolution':size,'channels':{'base_color':art},'uv_version':'triplanar@1','material_slot':0,'block_ref':ref,'execution_mode':'mock','roughness':.65,'metallic':0,'geometry_manifest_id':r.inputs.get('geometry_manifest_id')}
            ctx.progress(90,'纹理和材质绑定元数据已保存');res=ctx.resource('texture-assets','程序纹理 · '+style,meta)
            return AlgorithmResult(outputs={**meta,'texture_asset_id':res['id']},artifacts=[art],warnings=['程序化 Mock 纹理，不代表真实生成模型效果'])
        if task=='assembly.plan':
            plan=plan_for(r.inputs['structure'],r.seed);ctx.progress(80,'按结构顺序生成有序 BuildPlan');res=ctx.resource('build-plans','搭建计划',plan)
            art=ctx.json_artifact(plan,'build_plan.json');return AlgorithmResult(outputs={'plan':plan,'plan_id':res['id']},artifacts=[art],metrics={'step_count':len(plan['steps'])})
        if task=='simulation.validate':
            result=validate_assembly(r.inputs['structure']);ctx.progress(80,'完成轴对齐包围盒检查；未实现项保持 not_run');art=ctx.json_artifact(result,'validation.json')
            return AlgorithmResult(execution_mode='simulation',outputs=result,artifacts=[art],warnings=['非高保真物理仿真；不验收支撑、轨道滚通、精细碰撞或可达性'])
        if task=='perception.detect':
            ctx.progress(40,'加载固定演示场景；不对上传照片作真实识别');objects=[]
            codes=r.inputs.get('geometry_codes') or [block_ref(create())['geometry_code'],block_ref(create('full',[[4,7]]))['geometry_code'],block_ref(create('full',[[0,1]]))['geometry_code']]
            for i,code in enumerate(codes[:20]):
                x=.12+(i%3)*.065;y=.08+(i//3)*.065
                objects.append({'detected_instance_id':f'detected_{i+1}','class_id':f'demo_{i%3}','class_name':['表面直轨','表面弯轨','内部直孔'][i%3],'score':round(.97-i*.017,3),'bbox_xyxy':[90+i*155,135+(i%2)*30,210+i*155,255+(i%2)*30],'block_candidates':[block_ref(decode(code))],'definition_confirmed':True,'confirmation_scope':'demo_ground_truth_only','pose':{'frame_id':'world','child_frame_id':f'block_detected_{i+1}','position_m':[x,y,.024],'quaternion_xyzw':[0,0,0,1]},'occupied':False})
            snapshot={'execution_mode':'mock','objects':objects,'calibration_id':'demo-calibration@1','class_map_version':'demo-class-map@1','frame_id':'world','image_source':'synthetic_fixture','uploaded_artifact_id':r.inputs.get('artifact_id')};res=ctx.resource('perception-snapshots','演示 RGB-D 快照',snapshot)
            for obj in objects:obj['snapshot_id']=res['id']
            art=ctx.json_artifact({'snapshot_id':res['id'],**snapshot},'detections.json');return AlgorithmResult(outputs={'snapshot_id':res['id'],**snapshot},artifacts=[art],metrics={'object_count':len(objects)},warnings=['所有检测为已标注的合成演示结果；上传照片不会被本 Mock 推断'])
        if task=='pose.estimate':
            objs=r.inputs.get('objects',[])
            if not objs:raise CodeError('MISSING_DETECTIONS','请先运行检测')
            for obj in objs:PoseSE3(**obj['pose'])
            result={'snapshot_id':r.inputs['snapshot_id'],'estimates':[{'detected_instance_id':o['detected_instance_id'],'pose':o['pose'],'score':o['score'],'symmetry_info':'not_evaluated','source':'mock_ground_truth'} for o in objs],'execution_mode':'mock'}
            art=ctx.json_artifact(result,'poses.json');ctx.progress(90,'演示坐标与单位检查完成');return AlgorithmResult(outputs=result,artifacts=[art])
        if task=='grasp.plan':
            candidates=[];obj=r.inputs.get('object')
            if not obj or not obj.get('definition_confirmed'):raise CodeError('DEFINITION_UNCONFIRMED','必须确认实例的完整定义，不能以二维类别替代')
            p=obj['pose']['position_m']
            for i in range(4):
                pose=lambda z:{'frame_id':'world','child_frame_id':'gripper_candidate_'+str(i),'position_m':[p[0],p[1],z],'quaternion_xyzw':[0,0,0,1]}
                candidates.append({'grasp_id':f'grasp_{i+1}','snapshot_id':r.inputs['snapshot_id'],'detected_instance_id':obj['detected_instance_id'],'block_ref':obj['block_candidates'][0],'grasp_pose':pose(p[2]+.035),'approach_pose':pose(p[2]+.11),'retreat_pose':pose(p[2]+.14),'width_m':.052,'score':round(.95-i*.09,2),'collision_free':i!=2,'reachable':i!=3,'checks_scope':'mock_only','rejection_reason':'模拟碰撞' if i==2 else ('模拟不可达' if i==3 else None)})
            art=ctx.json_artifact(candidates,'grasps.json');ctx.progress(90,'生成演示候选与排除原因');return AlgorithmResult(outputs={'candidates':candidates,'snapshot_id':r.inputs['snapshot_id']},artifacts=[art])
        if task=='benchmark.run':
            kind=r.parameters.get('benchmark_type','recognition_2d');rng=random.Random(r.seed);predictions=[];failures=[]
            if kind=='recognition_2d':
                y=[i%3 for i in range(60)];pred=[(v+1)%3 if rng.random()<.13 else v for v in y];f1=[]
                for c in range(3):
                    tp=sum(a==c and b==c for a,b in zip(y,pred));fp=sum(a!=c and b==c for a,b in zip(y,pred));fn=sum(a==c and b!=c for a,b in zip(y,pred));f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
                metrics={'top1':sum(a==b for a,b in zip(y,pred))/len(y),'macro_f1':sum(f1)/3,'sample_count':len(y),'execution_mode':'mock'}
                predictions=[{'sample_id':f'sample_{i:03d}','ground_truth':a,'prediction':b,'texture_split':'unseen' if i%4==0 else 'seen'} for i,(a,b) in enumerate(zip(y,pred))];failures=[x for x in predictions if x['ground_truth']!=x['prediction']]
            elif kind=='pose_grasp':
                predictions=[{'sample_id':f'pose_{i:03d}','translation_error_m':round(rng.random()*.004,6),'rotation_error_rad':round(rng.random()*.05,6),'grasp_success_mock':rng.random()>.12} for i in range(30)]
                metrics={'translation_error_m':sum(p['translation_error_m'] for p in predictions)/30,'rotation_error_rad':sum(p['rotation_error_rad'] for p in predictions)/30,'grasp_success_rate_mock':sum(p['grasp_success_mock'] for p in predictions)/30,'attempts':30,'execution_mode':'mock'};failures=[p for p in predictions if not p['grasp_success_mock']]
            elif kind=='assembly':
                predictions=[{'sample_id':f'assembly_{i:03d}','complete_mock':rng.random()>.1,'steps':3+i%5} for i in range(20)];metrics={'completion_rate_mock':sum(p['complete_mock'] for p in predictions)/20,'sample_count':20,'execution_mode':'mock'};failures=[p for p in predictions if not p['complete_mock']]
            else:raise CodeError('UNSUPPORTED_BENCHMARK','未知评测任务')
            manifest={'schema_version':'run-manifest@1','benchmark_type':kind,'dataset_version':r.parameters.get('dataset_version','demo-synthetic@1'),'evaluator_version':'wemove-demo-evaluator@1','algorithm_version_id':r.algorithm_version_id,'seed':r.seed,'execution_mode':'mock','rule_pack_sha256':RULE['sha256'],'generator_version':RULE['generator_version'],'git_commit':os.getenv('GIT_COMMIT','source-distribution'),'runtime':platform.python_version(),'hardware':platform.machine(),'budget':r.parameters.get('budget',60),'parameters':r.parameters}
            arts=[ctx.json_artifact(metrics,'metrics.json'),ctx.json_artifact(predictions,'predictions.json'),ctx.json_artifact(failures,'failures.json'),ctx.json_artifact(manifest,'run_manifest.json')]
            csv='metric,value\n'+''.join(f'{k},{v}\n' for k,v in metrics.items());arts.append(ctx.artifact(csv.encode(),'text/csv','metrics.csv'))
            from html import escape
            html='<html lang="zh-CN"><meta charset="utf-8"><title>WEMOVE Benchmark</title><style>body{font-family:system-ui;margin:60px;color:#1e293b}pre{white-space:pre-wrap}.tag{color:#92400e}</style><h1>惟木 Benchmark 报告</h1><p class="tag">MOCK · 仅合成演示数据，不代表真实算法性能</p><h2>指标</h2><pre>'+escape(json.dumps(metrics,ensure_ascii=False,indent=2))+'</pre><h2>运行快照</h2><pre>'+escape(json.dumps(manifest,ensure_ascii=False,indent=2))+'</pre></html>'
            arts.append(ctx.artifact(html.encode(),'text/html','report.html'));res=ctx.resource('benchmark-runs','评测 · '+kind,{'metrics':metrics,'predictions':predictions,'failures':failures,'run_manifest':manifest,'artifacts':arts},'succeeded');ctx.progress(95,'评测指标已由合成预测计算，报告已写入')
            return AlgorithmResult(outputs={'run_id':res['id'],'run_manifest':manifest,'predictions':predictions,'failures':failures},metrics=metrics,artifacts=arts)
        if task in ['structure.import','structure.export']:
            s=validate_structure(r.inputs['structure']);art=ctx.json_artifact(s,'structure.json');return AlgorithmResult(outputs={'structure':s},artifacts=[art])
        if task=='report.export':
            art=ctx.json_artifact(r.inputs,'report.json');return AlgorithmResult(outputs={'exported':True},artifacts=[art])
        if task=='robot.dry_run':
            return AlgorithmResult(outputs={'motion_sent':False,'execution_scope':'mock','checks':{'plan_schema':'passed','hardware_collision':'not_run'}},warnings=['干运行不证明可安全控制真机'])
        raise CodeError('UNSUPPORTED_TASK','任务类型未由该 Provider 支持')
