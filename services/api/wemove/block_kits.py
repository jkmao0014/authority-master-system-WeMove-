"""Project-scoped kit recipes and immutable inventory snapshots."""
from copy import deepcopy
from uuid import UUID, uuid5
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from .db import Session, Resource, dump, now, event
from .block_center import require_project
from .track_service import shared
from wemove_codes import CodeError

NAMESPACE = UUID('25a2d9c8-af03-4f81-997d-2859937379f5')

def stable(value: str) -> str:
    return str(uuid5(NAMESPACE, value))

class KitInput(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=120, pattern=r'\S')
    data: dict

class KitPatch(BaseModel):
    expected_version: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=120, pattern=r'\S')
    data: dict

class VersionInput(BaseModel):
    expected_version: int = Field(ge=1)

def get_kit(db, rid):
    record = db.get(Resource, rid)
    if not record or record.kind != 'block-kits':
        raise HTTPException(404, '套装不存在')
    return record

def snapshot(db, record):
    key = stable(record.id + ':' + str(record.version))
    if not db.get(Resource, key):
        data = {k: deepcopy(dump(record)[k]) for k in ['id', 'name', 'version', 'status', 'data']}
        db.add(Resource(id=key, kind='block-kit-versions', project_id=record.project_id,
                        name=record.name, status='published', data=data))
        db.flush()

def seed(db, pid):
    require_project(db, pid)
    seed_id = stable(pid + ':seed')
    if db.get(Resource, seed_id):
        return
    for row in shared('kit-defaults'):
        record = Resource(id=stable(pid + ':' + row['id']), kind='block-kits', project_id=pid,
                          name=row['name'], status='active', version=1, data=row['data'])
        db.add(record)
        db.flush()
        snapshot(db, record)
    db.add(Resource(id=seed_id, kind='block-kit-seeds', project_id=pid, name='套装模板', status='published', data={}))

def require_scheme_kit(db, scheme: dict, pid: str):
    kit = scheme.get('kit')
    if not kit:
        return
    version = db.get(Resource, stable(kit['id'] + ':' + str(kit['version'])))
    if not version or version.kind != 'block-kit-versions' or version.project_id != pid:
        raise CodeError('KIT_NOT_REGISTERED', '当前项目未登记此套装版本，请先导入套装')
    frozen = shared('freeze-kit', record={**version.data, 'status': 'active'})
    if frozen != kit:
        raise CodeError('KIT_VERSION_MISMATCH', '方案套装与登记版本不一致')
    stock = shared('inventory', scheme=scheme)
    if stock['issues']:
        raise CodeError('INVENTORY_EXCEEDED', '；'.join(stock['issues']))

def create_router(auth, wrap):
    router = APIRouter(prefix='/api/v1', dependencies=[Depends(auth)])

    @router.get('/block-kits')
    def listing(project_id: str, include_archived: bool = False, page: int = Query(1, ge=1), page_size: int = Query(100, ge=1, le=500)):
        with Session.begin() as db:
            seed(db, project_id)
            query = select(Resource).where(Resource.kind == 'block-kits', Resource.project_id == project_id)
            if not include_archived:
                query = query.where(Resource.status == 'active')
            rows = db.scalars(query.order_by(Resource.created_at, Resource.id).offset((page-1)*page_size).limit(page_size))
            return wrap([dump(row) for row in rows], page=page, page_size=page_size)

    @router.post('/block-kits', status_code=201)
    def create(body: KitInput):
        data = shared('validate-kit', data=body.data)
        with Session.begin() as db:
            require_project(db, body.project_id)
            row = Resource(kind='block-kits', project_id=body.project_id, name=body.name.strip(), version=1, status='active', data=data)
            db.add(row)
            db.flush()
            snapshot(db, row)
            event(db, 'kit.created', row.id, {'version': 1}, 'block-kit')
            return wrap(dump(row))

    @router.get('/block-kits/{rid}')
    def get(rid: str):
        with Session() as db:
            return wrap(dump(get_kit(db, rid)))

    @router.get('/block-kits/{rid}/versions')
    def versions(rid: str):
        with Session() as db:
            kit = get_kit(db, rid)
            rows = db.scalars(select(Resource).where(Resource.kind == 'block-kit-versions', Resource.project_id == kit.project_id))
            return wrap(sorted([dump(r) for r in rows if r.data['id'] == rid], key=lambda r: r['data']['version']))

    @router.post('/block-kits/{rid}/snapshot')
    def freeze(rid: str):
        with Session() as db:
            return wrap(shared('freeze-kit', record=dump(get_kit(db, rid))))

    @router.patch('/block-kits/{rid}')
    def edit(rid: str, body: KitPatch):
        data = shared('validate-kit', data=body.data)
        with Session.begin() as db:
            record = get_kit(db, rid)
            snapshot(db, record)
            changed = db.execute(update(Resource).where(Resource.id == rid, Resource.version == body.expected_version,
                    Resource.status == 'active').values(name=body.name.strip(), data=data, version=body.expected_version+1, updated_at=now())).rowcount
            if not changed:
                raise CodeError('VERSION_CONFLICT', '套装已被其他编辑修改，请重新载入')
            db.expire_all()
            record = get_kit(db, rid)
            snapshot(db, record)
            event(db, 'kit.saved', rid, {'version': record.version}, 'block-kit')
            return wrap(dump(record))

    def set_status(rid, expected, value):
        with Session.begin() as db:
            record = get_kit(db, rid)
            snapshot(db, record)
            changed = db.execute(update(Resource).where(Resource.id == rid, Resource.version == expected,
                    Resource.status == ('active' if value == 'archived' else 'archived')).values(status=value, version=expected+1, updated_at=now())).rowcount
            if not changed:
                raise CodeError('VERSION_CONFLICT', '套装版本或状态已改变')
            db.expire_all()
            record = get_kit(db, rid)
            snapshot(db, record)
            event(db, 'kit.' + value, rid, {'version': record.version}, 'block-kit')
            return wrap(dump(record))

    @router.delete('/block-kits/{rid}')
    def archive(rid: str, expected_version: int = Query(..., ge=1)):
        return set_status(rid, expected_version, 'archived')

    @router.post('/block-kits/{rid}/restore')
    def restore(rid: str, body: VersionInput):
        return set_status(rid, body.expected_version, 'active')
    return router
