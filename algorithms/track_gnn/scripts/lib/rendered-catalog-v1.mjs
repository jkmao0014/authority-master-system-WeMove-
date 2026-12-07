import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';
export const BUNDLE=resolve(root,'assets/vendor/wemove-rendered/v1');
const read=f=>JSON.parse(readFileSync(resolve(BUNDLE,f)));
let cached;
export function renderedCatalog(){
    if(cached)return cached;
    const manifest=read('manifest.json');for(const[f,pin]of Object.entries(manifest.files))assert.equal(sha(readFileSync(resolve(BUNDLE,f))),pin.sha256,'Rendered asset changed '+f);
    const catalog=read('catalog.json'),proof=read('channels.json'),{proofSHA256,...body}=proof;
    assert.equal(sha(JSON.stringify(body)),proofSHA256);assert.equal(proof.sourceManifestSHA256,sha(readFileSync(resolve(BUNDLE,'manifest.json'))));
    for(const[f,h]of Object.entries(proof.sourcePins))assert.equal(sha(readFileSync(resolve(root,f))),h);
    const {WTrack,WCode}=createRequire(import.meta.url)(resolve(BUNDLE,'packages/compiled/core.cjs'));
    cached={manifest,catalog,proof,WTrack,WCode,assetHashes:Object.fromEntries(catalog.models.map(m=>[m.name+'.glb',m.sha256])),
        catalogIds:Object.fromEntries(catalog.models.map(m=>[m.name+'.glb',m.id])),modelMap:new Map(catalog.models.map(m=>[m.id,m]))};
    return cached;
}
export function validateRenderedBasin(e){const {proof}=renderedCatalog();assert.equal(stable(e),stable(proof.basin),'Rendered basin evidence changed');return true;}
const directions=[[1,0,0],[0,-1,0],[-1,0,0],[0,1,0]];
const rotated=(p,r)=>[Math.cos(r)*p[0]-Math.sin(r)*p[1],Math.sin(r)*p[0]+Math.cos(r)*p[1],p[2]];
const directionOf=n=>directions.findIndex(d=>d.reduce((v,x,i)=>v+x*n[i],0)>.999);
export function renderedRegistry(){
    const {catalog,proof}=renderedCatalog(),modes=[];
    for(const source of proof.models){const model=catalog.models.find(m=>m.id===source.modelId),byId=new Map(model.ports.map(p=>[p.id,p]));
        for(const channel of source.channels)for(const reverse of channel.terminal?[false]:[false,true])for(let q=0;q<4;q++){
            const input=byId.get(reverse?channel.outputPortId:channel.inputPortId),output=channel.terminal?null:byId.get(reverse?channel.inputPortId:channel.outputPortId),rotation=q*Math.PI/2;
            const point=p=>{const v=rotated(p.position_m,rotation);return{x:v[0]/.048,y:(v[2]+.024-.008)/.048,z:-v[1]/.048};};
            const ip=point(input),op=output?point(output):null,inputOpening=directionOf(rotated(input.normal,rotation)),outputDir=output?directionOf(rotated(output.normal,rotation)):null;
            assert(inputOpening>=0&&(!output||outputDir>=0));
            modes.push({id:model.id+':mesh:'+input.id+'>'+ (output?.id??'basin')+':'+q,modelName:model.name+'.glb',catalogModelId:model.id,rotation,
                inputPortId:input.id,outputPortId:output?.id??null,inputTravelDir:(inputOpening+2)%4,inputOpening,outputDir,terminal:channel.terminal,
                entryLane:Math.abs(input.position_m[2]-.024)<1e-5?'top':'lower',exitLane:output&&Math.abs(output.position_m[2]-.024)<1e-5?'top':'lower',
                ability:op&&op.y<ip.y-1e-5?'drop':op&&inputOpening!==(outputDir+2)%4?'curve':'straight',heightDeltaCells:op?op.y-ip.y:0,
                geometryStatus:'verified',geometryEvidenceSHA256:proof.proofSHA256,geometryPorts:{input:{point:ip},output:op?{point:op}:null}});
        }
    }
    return{version:'rendered-certified-channels-v1',modes,SHA256:sha(stable(modes))};
}
export function exportRenderedScheme(s){
    const {modelMap,WTrack}=renderedCatalog(),definitions={},instances=[];
    for(const e of s.entities){const id='rendered/'+e.modelName.slice(0,-4),model=modelMap.get(id);assert(model,'Unknown rendered model');
        definitions[id]={kind:'catalog',model_id:id,model_sha256:model.sha256};instances.push({id:e.instanceId,definition_ref:id,
            position_m:[(e.col+.5)*.048,-(e.row+.5)*.048,(e.layer+.5)*.048],quaternion_xyzw:[0,0,Math.sin(e.rotation/2),Math.cos(e.rotation/2)]});}
    const endpoint=v=>({instance_id:v.instanceId,port_id:v.inputPortId});
    const scheme={schema_version:'wemove-track-scheme@1',scheme_id:'',name:'GNN渲染版套装轨道',category:'custom',revision:1,world_frame:'world',unit:'m',
        description:'使用套装原始渲染版网格；旧GNN权重作迁移排序，需物理复核。',definitions,instances,
        build_order:[...s.entities].sort((a,b)=>a.layer-b.layer).map(e=>e.instanceId),start:endpoint(s.visits[0]),finish:endpoint(s.visits.at(-1)),connections:[],
        ball:{radius_m:.008,initial_speed_mps:.75,friction:.2,restitution:.05}};
    const valid=WTrack.validate(scheme);valid.connections=WTrack.check(valid).connections;return WTrack.validate(valid);
}
export async function renderedEngine(){
    const {manifest}=renderedCatalog(),engine=resolve(BUNDLE,'apps/web/public/vendor/marble-sim.mjs');
    assert.equal(sha(readFileSync(engine)),manifest.nativeEngineSHA256);
    return import(pathToFileURL(engine).href);
}
