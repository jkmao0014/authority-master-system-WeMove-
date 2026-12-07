"""Bind GNN searches to registered kit versions; preserve exact catalog identities."""
from copy import deepcopy
import re
from uuid import UUID

from fastapi import HTTPException
from .db import Resource, Session
from .block_center import require_project
from .block_kits import stable
from .track_service import shared


def registered_kit(ref):
    if not isinstance(ref, dict) or set(ref) != {'id', 'version', 'project_id'}:
        raise HTTPException(422, '请提供套装ID、版本和项目ID')
    if type(ref['version']) is not int or ref['version'] < 1:
        raise HTTPException(422, '套装版本无效')
    with Session() as db:
        require_project(db, ref['project_id'])
        current = db.get(Resource, ref['id'])
        version = db.get(Resource, stable(f"{ref['id']}:{ref['version']}"))
        if (not current or current.kind != 'block-kits' or current.status != 'active'
                or current.project_id != ref['project_id'] or not version
                or version.kind != 'block-kit-versions' or version.project_id != ref['project_id']):
            raise HTTPException(422, '套装不存在、已归档或版本不属于当前项目')
        return shared('freeze-kit', record={**version.data, 'status': 'active'})


def model_name(definition):
    if definition.get('kind') != 'catalog':
        return None
    model = definition.get('model_id', '')
    if re.fullmatch(r'rendered/([1-9]|10|11|12|MK)', model):
        return model.split('/')[1] + '.glb'
    if model in ('base/base', 'edited/1'):
        return '1.glb'
    if re.fullmatch(r'edited/([2-9]|10|11|MK)', model):
        return model.split('/')[1] + '.glb'
    return None


def kit_inventory(kit, asset_hashes, catalog_hashes=None):
    inventory, definitions, unsupported = {}, {}, []
    rendered = [item['definition'].get('model_id', '').startswith('rendered/') for item in kit['data']['items']]
    if any(rendered) and not all(rendered):
        raise HTTPException(422, '当前生成器不能在同一套装中混用渲染版与其他版本')
    for item in kit['data']['items']:
        definition = item['definition']
        name = model_name(definition)
        expected = (catalog_hashes or {}).get(definition.get('model_id')) if all(rendered) else asset_hashes.get(name)
        if name is None or expected != definition.get('model_sha256'):
            unsupported.append(definition.get('model_id', item['name']))
            continue
        if name in definitions and definitions[name] != definition:
            raise HTTPException(422, '套装包含同一型号的多种定义，当前生成器不能混用')
        inventory[name] = inventory.get(name, 0) + item['quantity']
        definitions[name] = deepcopy(definition)
    if unsupported:
        raise HTTPException(422, '当前生成器尚未接入套装中的实际模型：' + '、'.join(unsupported)
                            + '。请先完成模型接入；不会替换版本或忽略型号。')
    if sum(inventory.values()) != kit['data']['capacity']:
        raise HTTPException(422, '套装数量不完整')
    return inventory


def save_round(result, kit, project_id):
    try:
        search_id = str(UUID(result['searchId']))
        candidate_ids = [entry['candidateId'] for entry in result['entries']]
    except (KeyError, ValueError, TypeError):
        raise HTTPException(502, 'GNN返回的搜索记录无效')
    with Session.begin() as db:
        if db.get(Resource, search_id):
            raise HTTPException(409, 'GNN搜索ID重复')
        db.add(Resource(id=search_id, kind='gnn-kit-searches', project_id=project_id,
                        name=kit['name'], status='published',
                        data={'kit': deepcopy(kit), 'candidate_ids': candidate_ids}))
    result['kit'] = deepcopy(kit)
    return result


def round_context(search_id):
    try:
        key = str(UUID(search_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(422, '搜索ID无效')
    with Session() as db:
        row = db.get(Resource, key)
        if not row or row.kind != 'gnn-kit-searches':
            return None
        require_project(db, row.project_id)
        return deepcopy(row.data)


def bind_scheme(scheme, context, candidate_id):
    if candidate_id not in context['candidate_ids']:
        raise HTTPException(422, '候选不属于该套装搜索')
    scheme = deepcopy(scheme)
    kit = context['kit']
    # edited/1 and base/base share the same source GLB. Keep the kit's identity
    # so existing inventory validation can count supports without extra stock.
    originals = {model_name(item['definition']): item['definition'] for item in kit['data']['items']}
    for key, definition in scheme['definitions'].items():
        original = originals.get(model_name(definition))
        if original and original.get('model_sha256') == definition.get('model_sha256'):
            scheme['definitions'][key] = deepcopy(original)
    scheme['kit'] = deepcopy(kit)
    return shared('validate', scheme=scheme)
