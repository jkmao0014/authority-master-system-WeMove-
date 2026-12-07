"""Pure Python decimal codec. Shared rules and vectors with block-code-ts."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[3]
RULE = json.loads((ROOT / 'rule_packs/demo-900102.json').read_text())
BODIES = ['full', 'three_quarter', 'half']
class CodeError(ValueError):
    def __init__(self, code: str, message: str, path: str = 'value'):
        self.code, self.path = code, path
        super().__init__(message)
def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
def pack_pair(a: int, b: int) -> int:
    if type(a) is not int or type(b) is not int or not (0 <= a <= 255 and 0 <= b <= 255) or a == b:
        raise CodeError('INVALID_FEATURE_PAIR', '端点必须是 0–255 内不同的整数')
    return (min(a, b) << 8) | max(a, b)
def normalize(spec: dict) -> dict:
    return {**spec, 'features': sorted([dict(f) for f in spec['features']], key=lambda f: (1 if f['kind'] == 'point_pair' else 2, f['profile_id'], f['value']))}
def validate(spec: dict) -> dict:
    if spec.get('schema_version') != 'block-spec@1': raise CodeError('INVALID_SCHEMA', '不支持的定义协议')
    if spec.get('rule_pack_id') != RULE['code']: raise CodeError('UNKNOWN_RULE_PACK', '规则未提供，不生成替代积木', 'rule_pack_id')
    if spec.get('rule_pack_sha256') != RULE['sha256']: raise CodeError('RULE_PACK_CONFLICT', '规则摘要冲突', 'rule_pack_sha256')
    if spec.get('body_kind') not in BODIES: raise CodeError('INVALID_BODY', '未知基础形状')
    features = spec.get('features')
    if not isinstance(features, list) or len(features) > 99: raise CodeError('FEATURE_LIMIT', '最多支持 99 个特征')
    seen: set[tuple] = set()
    for i, f in enumerate(features):
        path = f'features.{i}'
        if f.get('kind') not in ['point_pair', 'basic6']: raise CodeError('INVALID_FEATURE', '未知特征', path)
        if f.get('profile_id') not in RULE['profiles']: raise CodeError('UNSUPPORTED_PROFILE', '参数配置不存在', path)
        v = f.get('value')
        if type(v) is not int or not 0 <= v <= 65535: raise CodeError('INVALID_FEATURE', '特征值超出范围', path)
        if f['kind'] == 'basic6':
            if v > 63: raise CodeError('INVALID_FEATURE', '六位值超出范围', path)
            raise CodeError('UNSUPPORTED_TEMPLATE', '正式六位模板未交接，不能猜测', path)
        a, b = v >> 8, v & 255
        points = {p['point_index'] for p in RULE['points']}
        if a not in points or b not in points: raise CodeError('UNKNOWN_POINT', '端点不在规则点表', path)
        if a >= b or [a,b] not in RULE['allowed_pairs']: raise CodeError('INVALID_FEATURE_PAIR', '不允许的点对', path)
        key = (f['kind'], f['profile_id'], v)
        if key in seen: raise CodeError('DUPLICATE_FEATURE', '重复特征', path)
        seen.add(key)
    return normalize(spec)
def encode(spec: dict) -> str:
    s = validate(spec)
    records = ''.join(f"{1 if f['kind']=='point_pair' else 2}{f['profile_id']}{f['value']:05d}" for f in s['features'])
    payload = f"01{s['rule_pack_id']}{BODIES.index(s['body_kind'])}{len(s['features']):02d}{records}"
    return payload + f'{98 - int(payload + "00") % 97:02d}'
def parse_syntax(code: str) -> dict:
    if not isinstance(code, str) or not re.fullmatch(r'[0-9]{13,904}', code): raise CodeError('INVALID_CODE', '请输入完整数字串并保留前导零')
    if code[:2] != '01': raise CodeError('UNKNOWN_VERSION', '未知协议版本')
    n = int(code[9:11])
    if len(code) != 13 + n*9: raise CodeError('INVALID_LENGTH', '长度与特征数不符')
    if int(code) % 97 != 1: raise CodeError('CHECKSUM_MISMATCH', '校验位错误')
    if code[8] not in '012': raise CodeError('INVALID_BODY', '未知基础形状')
    features=[]
    for i in range(n):
        r=code[11+i*9:20+i*9]
        if r[0] not in '12': raise CodeError('INVALID_FEATURE','未知特征种类')
        features.append({'kind':'point_pair' if r[0]=='1' else 'basic6','profile_id':r[1:4],'value':int(r[4:])})
    return {'schema_version':'block-spec@1','rule_pack_id':code[2:8],'rule_pack_sha256':RULE['sha256'],'body_kind':BODIES[int(code[8])],'features':features}
def decode(code: str) -> dict:
    s=parse_syntax(code); validate(s)
    if encode(s)!=code: raise CodeError('NON_CANONICAL_CODE',f'规范串为 {encode(s)}')
    return s
def block_ref(spec: dict) -> dict:
    s=validate(spec)
    return {'geometry_code':encode(s),'definition_hash':sha256(canonical(s)+RULE['sha256']),'rule_pack_sha256':RULE['sha256']}
def create(body='full', pairs=None, profile='000') -> dict:
    return {'schema_version':'block-spec@1','rule_pack_id':RULE['code'],'rule_pack_sha256':RULE['sha256'],'body_kind':body,'features':[{'kind':'point_pair','profile_id':profile,'value':pack_pair(*p)} for p in (pairs if pairs is not None else [[4,5]])]}
def legacy_decode(scheme: str, value: str, representation: str, rule_pack_id: str | None, body_kind: str | None, profile_id: str | None) -> dict:
    if not all([rule_pack_id,body_kind,profile_id]): raise CodeError('MISSING_CONTEXT','短码必须明确规则、形状与参数')
    if rule_pack_id != RULE['code']: raise CodeError('UNKNOWN_RULE_PACK','规则未交接')
    if representation=='chars': raise CodeError('MISSING_CHARSET','正式自定义字符表未交接，不使用标准 Base64 替代')
    try: v=int(value,2 if representation=='binary' else 10)
    except ValueError as exc: raise CodeError('INVALID_CODE','短码不是有效整数') from exc
    s=create(body_kind,[],profile_id);s['features']=[{'kind':'basic6' if scheme=='legacy_basic6' else 'point_pair','profile_id':profile_id,'value':v}]
    validate(s);return s
