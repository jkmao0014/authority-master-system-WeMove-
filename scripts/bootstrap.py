from pathlib import Path
import json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
points=[
(0,'x-',[-.5,0,0],[1,0,0],[-1,0,0]),(1,'x+',[.5,0,0],[-1,0,0],[1,0,0]),
(2,'z-',[0,0,-.5],[0,0,1],[0,0,-1]),(3,'z+',[0,0,.5],[0,0,-1],[0,0,1]),
(4,'y+',[-.5,.5,0],[1,0,0],[0,1,0]),(5,'y+',[.5,.5,0],[-1,0,0],[0,1,0]),
(6,'y+',[0,.5,-.5],[0,0,1],[0,1,0]),(7,'y+',[0,.5,.5],[0,0,-1],[0,1,0]),
(8,'y+',[-.5,.5,-.28],[1,0,0],[0,1,0]),(9,'y+',[.5,.5,.28],[-1,0,0],[0,1,0]),
(10,'y-',[0,-.5,0],[0,1,0],[0,-1,0]),(11,'y+',[0,.5,0],[0,-1,0],[0,1,0])]
r={'schema_version':'wemove-rule-pack@1','code':'900102','version':'1.1.0','name':'惟木 · 48 mm 程序演示规则','source':'48 mm 基准程序演示点表；源码点表由 900201 独立登记','execution_scope':'demo_only','native_frame':'Y-up','unit':'m','dimensions':{'full':[.048,.048,.048],'three_quarter':[.048,.036,.048],'half':[.048,.024,.048]},'profiles':{'000':{'radius_m':.007,'control_m':.025,'extension_m':.009},'001':{'radius_m':.009,'control_m':.025,'extension_m':.012}},'points':[{'point_index':i,'face_id':f,'display_position':p,'cut_position':p,'cut_normal':n,'surface_normal':s} for i,f,p,n,s in points], 'allowed_pairs':[[0,1],[2,3],[4,5],[6,7],[4,7],[5,6],[8,9],[10,11],[0,3],[1,2]],'templates':{},'legacy_charset':None,'legacy_status':'not_provided','max_features_for_geometry':8,'generator_version':'wemove-sdf@1.0.0','grid_profiles':{'preview':26,'standard':42},'native_to_local':'[x,y,z] -> [x,-z,y]','geometry_tolerance_m':.002}
raw=json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))
r['sha256']=hashlib.sha256(raw.encode()).hexdigest()
(ROOT/'rule_packs/demo-900102.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
(ROOT/'packages/block-code-ts/rule.ts').write_text('namespace WCode { export const RULE: RulePack = '+json.dumps(r,ensure_ascii=False)+'; }\n')
(ROOT/'apps/web/public/vendor').mkdir(parents=True,exist_ok=True)
print(r['sha256'])
