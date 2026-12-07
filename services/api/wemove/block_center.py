"""Project-scoped block entries with immutable history and optimistic concurrency."""
from __future__ import annotations

from copy import deepcopy
from uuid import NAMESPACE_URL, uuid5
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, update
from .db import Session, Resource, dump, event, now
from .track_service import CATALOG, shared
from wemove_codes import CodeError


class EntryInput(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=120)
    data: dict

    @field_validator('name')
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('积木名称不能为空')
        return value.strip()


class EntryPatch(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    expected_version: int = Field(ge=1)
    data: dict

    @field_validator('name')
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('积木名称不能为空')
        return value.strip()


class VersionInput(BaseModel):
    expected_version: int = Field(ge=1)


def stable_id(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, 'sim2real:block-center:' + value))


def require_project(db, project_id: str) -> Resource:
    project = db.scalar(select(Resource).where(Resource.id == project_id, Resource.kind == 'projects').with_for_update())
    if not project or project.status == 'archived':
        raise CodeError('PROJECT_NOT_FOUND', '项目不存在或已归档')
    return project


def get_entry(db, entry_id: str) -> Resource:
    entry = db.get(Resource, entry_id)
    if not entry or entry.kind != 'block-center':
        raise HTTPException(404, '积木条目不存在')
    return entry


def save_snapshot(db, entry: Resource) -> None:
    version_id = stable_id(f'{entry.id}:version:{entry.version}')
    if not db.get(Resource, version_id):
        db.add(Resource(id=version_id, kind='block-center-versions', project_id=entry.project_id,
                        name=entry.name, status='published', data={'entry_id': entry.id, 'version': entry.version,
                        'name': entry.name, 'status': entry.status, 'data': deepcopy(entry.data)}))


def ensure_catalog(db, project_id: str) -> None:
    require_project(db, project_id)
    seed_id = stable_id(project_id + ':catalog-seed')
    if db.get(Resource, seed_id):
        return
    for model in CATALOG:
        entry_id = stable_id(project_id + ':' + model['id'])
        if db.get(Resource, entry_id):
            continue
        entry = Resource(id=entry_id, kind='block-center', project_id=project_id,
                         name=model['name'], version=1, status='active',
                         data={'definition': {'kind': 'catalog', 'model_id': model['id'], 'model_sha256': model['sha256']},
                               'category': model['family'], 'description': '', 'thumbnail': model['thumbnail'],
                               'source_model_id': model['id']})
        db.add(entry)
        db.flush()
        save_snapshot(db, entry)
    db.add(Resource(id=seed_id, kind='block-center-seeds', project_id=project_id,
                    name='来源积木初始化', status='published', data={'catalog_count': len(CATALOG)}))
    event(db, 'block-center.initialized', seed_id, {'project_id': project_id, 'count': len(CATALOG)}, 'block-center')


def validate_data(data: dict) -> dict:
    return shared('validate-center', data=data)


def create_router(auth, wrap):
    router = APIRouter(prefix='/api/v1', dependencies=[Depends(auth)])

    @router.get('/block-center')
    def entries(project_id: str, include_archived: bool = False,
                page: int = Query(1, ge=1), page_size: int = Query(100, ge=1, le=500)):
        with Session.begin() as db:
            ensure_catalog(db, project_id)
            query = select(Resource).where(Resource.kind == 'block-center', Resource.project_id == project_id)
            if not include_archived:
                query = query.where(Resource.status == 'active')
            query = query.order_by(Resource.created_at, Resource.id).offset((page-1)*page_size).limit(page_size)
            return wrap([dump(entry) for entry in db.scalars(query)], page=page, page_size=page_size)

    @router.post('/block-center', status_code=201)
    def create(body: EntryInput):
        data = validate_data(body.data)
        with Session.begin() as db:
            require_project(db, body.project_id)
            entry = Resource(kind='block-center', project_id=body.project_id,
                             name=body.name, status='active', version=1, data=data)
            db.add(entry)
            db.flush()
            save_snapshot(db, entry)
            event(db, 'block-center.created', entry.id, {'name': entry.name, 'version': entry.version}, 'block-center')
            return wrap(dump(entry))

    @router.get('/block-center/{entry_id}')
    def get(entry_id: str):
        with Session() as db:
            return wrap(dump(get_entry(db, entry_id)))

    @router.get('/block-center/{entry_id}/versions')
    def versions(entry_id: str):
        with Session() as db:
            entry = get_entry(db, entry_id)
            rows = db.scalars(select(Resource).where(Resource.kind == 'block-center-versions', Resource.project_id == entry.project_id))
            selected = [dump(row) for row in rows if row.data.get('entry_id') == entry_id]
            return wrap(sorted(selected, key=lambda row: row['data']['version']))

    @router.patch('/block-center/{entry_id}')
    def patch(entry_id: str, body: EntryPatch):
        data = validate_data(body.data)
        with Session.begin() as db:
            entry = get_entry(db, entry_id)
            save_snapshot(db, entry)
            changed = db.execute(update(Resource).where(Resource.id == entry_id, Resource.version == body.expected_version,
                                 Resource.status == 'active').values(name=body.name, data=data, version=body.expected_version+1, updated_at=now())).rowcount
            if not changed:
                raise CodeError('VERSION_CONFLICT', '积木状态或版本已改变，请重新载入')
            db.expire_all()
            entry = get_entry(db, entry_id)
            save_snapshot(db, entry)
            event(db, 'block-center.saved', entry_id, {'version': entry.version}, 'block-center')
            return wrap(dump(entry))

    def set_status(entry_id: str, expected_version: int, status: str):
        with Session.begin() as db:
            entry = get_entry(db, entry_id)
            save_snapshot(db, entry)
            previous = 'active' if status == 'archived' else 'archived'
            changed = db.execute(update(Resource).where(Resource.id == entry_id, Resource.version == expected_version,
                                 Resource.status == previous).values(status=status, version=expected_version+1, updated_at=now())).rowcount
            if not changed:
                raise CodeError('VERSION_CONFLICT', '积木状态或版本已改变，请重新载入')
            db.expire_all()
            entry = get_entry(db, entry_id)
            save_snapshot(db, entry)
            event(db, 'block-center.'+status, entry_id, {'version': entry.version}, 'block-center')
            return wrap(dump(entry))

    @router.delete('/block-center/{entry_id}')
    def archive(entry_id: str, expected_version: int = Query(..., ge=1)):
        return set_status(entry_id, expected_version, 'archived')

    @router.post('/block-center/{entry_id}/restore')
    def restore(entry_id: str, body: VersionInput):
        return set_status(entry_id, body.expected_version, 'active')

    return router
