/** Independent decimal geometry protocol; no Vue, DOM or geometry dependency. */
namespace WCode {
  export type Vec3 = [number, number, number];
  export type Body = 'full'|'three_quarter'|'half';
  export interface Feature {kind:'point_pair'|'basic6'; profile_id:string; value:number}
  export interface RulePoint { point_index:number; face_id:string; display_position:Vec3; cut_position:Vec3; cut_normal:Vec3; surface_normal:Vec3 }
  export interface RulePack {schema_version:string;code:string;version:string;name:string;source:string;execution_scope:string;native_frame:string;unit:string;dimensions:Record<Body,Vec3>;profiles:Record<string,{radius_m:number;control_m:number;extension_m:number}>;points:RulePoint[];allowed_pairs:number[][];templates:Record<string,unknown>;legacy_charset:string|null;legacy_status:string;max_features_for_geometry:number;generator_version:string;grid_profiles:Record<string,number>;native_to_local:string;geometry_tolerance_m:number;sha256:string}
  export interface Spec {schema_version:'block-spec@1';rule_pack_id:string;rule_pack_sha256:string;body_kind:Body;features:Feature[]}
  export interface BlockRef {geometry_code:string;definition_hash:string;rule_pack_sha256:string;block_definition_id?:string}
  export class CodeError extends Error {constructor(public code:string,message:string,public path='value'){super(message);this.name='CodeError'}}
  export const bodies:Body[]=['full','three_quarter','half'];
  export const fail=(c:string,m:string,p='value'):never=>{throw new CodeError(c,m,p)};
  export function mod97(s:string):number {let r=0;for(const c of s) r=(r*10+Number(c))%97;return r}
  export function packPair(a:number,b:number):number {if(!Number.isInteger(a)||!Number.isInteger(b)||a<0||b<0||a>255||b>255||a===b) return fail('INVALID_FEATURE_PAIR','端点必须是 0–255 内不同的整数');return Math.min(a,b)*256+Math.max(a,b)}
  export function normalize(s:Spec):Spec {const f=s.features.map(x=>({...x})).sort((a,b)=>(a.kind==='point_pair'?1:2)-(b.kind==='point_pair'?1:2)||a.profile_id.localeCompare(b.profile_id)||a.value-b.value);return {...s,features:f}}
  export function validateSpec(s:Spec):Spec {
    if(s.schema_version!=='block-spec@1') fail('INVALID_SCHEMA','不支持的定义协议');
    if(s.rule_pack_id!==RULE.code) fail('UNKNOWN_RULE_PACK','规则包尚未提供，拒绝生成替代积木','rule_pack_id');
    if(s.rule_pack_sha256!==RULE.sha256) fail('RULE_PACK_CONFLICT','规则摘要不一致，禁止覆盖','rule_pack_sha256');
    if(!bodies.includes(s.body_kind)) fail('INVALID_BODY','不支持的基础形状','body_kind');
    if(s.features.length>99) fail('FEATURE_LIMIT','协议最多支持 99 个特征','features');
    const seen=new Set<string>();
    s.features.forEach((f,i)=>{
      const path=`features.${i}`;
      if(!['point_pair','basic6'].includes(f.kind)) fail('INVALID_FEATURE','未知特征种类',path);
      if(!/^\d{3}$/.test(f.profile_id)||!RULE.profiles[f.profile_id]) fail('UNSUPPORTED_PROFILE','参数配置不存在',path);
      if(!Number.isInteger(f.value)||f.value<0||f.value>65535) fail('INVALID_FEATURE','特征值超出范围',path);
      if(f.kind==='basic6') {if(f.value>63) fail('INVALID_FEATURE','六位模板值须为 0–63',path);fail('UNSUPPORTED_TEMPLATE','正式六位模板未交接，演示规则不猜测模板',path)}
      const a=f.value>>8,b=f.value&255;
      if(!RULE.points.some(p=>p.point_index===a)||!RULE.points.some(p=>p.point_index===b)) fail('UNKNOWN_POINT','端点不在当前规则点表',path);
      if(a>=b||!RULE.allowed_pairs.some(p=>p[0]===a&&p[1]===b)) fail('INVALID_FEATURE_PAIR','点对不在允许连接表中',path);
      const key=`${f.kind}:${f.profile_id}:${f.value}`;
      if(seen.has(key)) fail('DUPLICATE_FEATURE','重复轨道不允许发布',path);seen.add(key);
    });return normalize(s);
  }
  export function encode(s:Spec):string {const n=validateSpec(s);const records=n.features.map(f=>(f.kind==='point_pair'?'1':'2')+f.profile_id+String(f.value).padStart(5,'0')).join('');const payload='01'+n.rule_pack_id+bodies.indexOf(n.body_kind)+String(n.features.length).padStart(2,'0')+records;return payload+String(98-mod97(payload+'00')).padStart(2,'0')}
  export function parseSyntax(code:string):{rule_pack_id:string;body_kind:Body;features:Feature[]} {
    if(typeof code!=='string'||!/^\d+$/.test(code)||code.length>904||code.length<13) fail('INVALID_CODE','请输入保留前导零的完整数字串');
    if(code.slice(0,2)!=='01') fail('UNKNOWN_VERSION','不支持的编码协议版本');
    const n=Number(code.slice(9,11));if(code.length!==13+9*n) fail('INVALID_LENGTH','特征数量与编码长度不匹配');
    if(mod97(code)!==1) fail('CHECKSUM_MISMATCH','校验位错误，请核对复制内容');
    const body=bodies[Number(code[8])];if(!body) fail('INVALID_BODY','未知基础形状');
    const features:Feature[]=[];for(let i=0;i<n;i++){const r=code.slice(11+i*9,20+i*9);if(!['1','2'].includes(r[0]))fail('INVALID_FEATURE','特征种类错误');features.push({kind:r[0]==='1'?'point_pair':'basic6',profile_id:r.slice(1,4),value:Number(r.slice(4))})}return {rule_pack_id:code.slice(2,8),body_kind:body,features}
  }
  export function decode(code:string):Spec {const p=parseSyntax(code);const s:Spec={schema_version:'block-spec@1',...p,rule_pack_sha256:RULE.sha256};validateSpec(s);if(encode(s)!==code) fail('NON_CANONICAL_CODE',`特征次序不规范，规范串为 ${encode(s)}`);return s}
  export function create(body:Body='full',pairs:number[][]=[[4,5]],profile='000'):Spec{return {schema_version:'block-spec@1',rule_pack_id:RULE.code,rule_pack_sha256:RULE.sha256,body_kind:body,features:pairs.map(p=>({kind:'point_pair',profile_id:profile,value:packPair(p[0],p[1])}))}}
  export function canonical(value:unknown):string {if(value===null||typeof value!=='object')return JSON.stringify(value);if(Array.isArray(value))return '['+value.map(canonical).join(',')+']';const o=value as Record<string,unknown>;return '{'+Object.keys(o).sort().map(k=>JSON.stringify(k)+':'+canonical(o[k])).join(',')+'}'}
  /** Synchronous SHA-256 for deterministic Node/browser hashes, including file:// preview. */
  export function sha256(text:string):string {
    const bytes=new TextEncoder().encode(text);const n=((bytes.length+9+63)>>6)<<6;const data=new Uint8Array(n);data.set(bytes);data[bytes.length]=128;new DataView(data.buffer).setUint32(n-4,bytes.length*8,false);
    const K=[0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
    let h=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];const ro=(x:number,n:number)=>(x>>>n)|(x<<(32-n));const w=new Uint32Array(64),dv=new DataView(data.buffer);
    for(let o=0;o<n;o+=64){for(let i=0;i<16;i++)w[i]=dv.getUint32(o+i*4,false);for(let i=16;i<64;i++){const x=w[i-15],y=w[i-2];w[i]=w[i-16]+(ro(x,7)^ro(x,18)^(x>>>3))+w[i-7]+(ro(y,17)^ro(y,19)^(y>>>10))}let[a,b,c,d,e,f,g,hh]=h;for(let i=0;i<64;i++){const t1=(hh+(ro(e,6)^ro(e,11)^ro(e,25))+((e&f)^(~e&g))+K[i]+w[i])|0,t2=((ro(a,2)^ro(a,13)^ro(a,22))+((a&b)^(a&c)^(b&c)))|0;hh=g;g=f;f=e;e=(d+t1)|0;d=c;c=b;b=a;a=(t1+t2)|0}h=h.map((v,i)=>(v+[a,b,c,d,e,f,g,hh][i])>>>0)}return h.map(v=>v.toString(16).padStart(8,'0')).join('')
  }
  export function blockRef(s:Spec):BlockRef {const n=validateSpec(s);return {geometry_code:encode(n),definition_hash:sha256(canonical(n)+RULE.sha256),rule_pack_sha256:RULE.sha256}}
}
