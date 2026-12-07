from __future__ import annotations
import os,uuid,datetime
from pathlib import Path
from sqlalchemy import create_engine, String, Text, JSON, Integer, ForeignKey, UniqueConstraint, select
from sqlalchemy.orm import DeclarativeBase,Mapped,mapped_column,sessionmaker
ROOT=Path(__file__).resolve().parents[3]
DATA=Path(os.getenv('WEMOVE_DATA_DIR',str(ROOT/'.local-data')));DATA.mkdir(parents=True,exist_ok=True)
DATABASE_URL=os.getenv('DATABASE_URL','sqlite:///'+str(DATA/'platform.db'))
engine=create_engine(DATABASE_URL,connect_args={'check_same_thread':False,'timeout':30} if DATABASE_URL.startswith('sqlite') else {},pool_pre_ping=True)
Session=sessionmaker(engine,expire_on_commit=False)
def uid():return str(uuid.uuid4())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00','Z')
class Base(DeclarativeBase):pass
class Resource(Base):
    __tablename__='resources'
    id:Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    kind:Mapped[str]=mapped_column(String(40),index=True)
    project_id:Mapped[str|None]=mapped_column(String(36),nullable=True,index=True)
    name:Mapped[str]=mapped_column(String(180),default='')
    status:Mapped[str]=mapped_column(String(32),default='draft')
    version:Mapped[int]=mapped_column(Integer,default=1)
    data:Mapped[dict]=mapped_column(JSON,default=dict)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    updated_at:Mapped[str]=mapped_column(String(40),default=now)
class Job(Base):
    __tablename__='jobs'
    id:Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    project_id:Mapped[str]=mapped_column(ForeignKey('resources.id',ondelete='RESTRICT'),index=True)
    job_type:Mapped[str]=mapped_column(String(60),index=True)
    status:Mapped[str]=mapped_column(String(32),default='queued',index=True)
    progress:Mapped[int]=mapped_column(Integer,default=0)
    idempotency_key:Mapped[str|None]=mapped_column(String(160),unique=True,nullable=True)
    request:Mapped[dict]=mapped_column(JSON)
    result:Mapped[dict|None]=mapped_column(JSON,nullable=True)
    error:Mapped[dict|None]=mapped_column(JSON,nullable=True)
    cancel_requested:Mapped[int]=mapped_column(Integer,default=0)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    started_at:Mapped[str|None]=mapped_column(String(40),nullable=True)
    finished_at:Mapped[str|None]=mapped_column(String(40),nullable=True)
class Event(Base):
    __tablename__='events'
    event_id:Mapped[int]=mapped_column(Integer,primary_key=True,autoincrement=True)
    event_type:Mapped[str]=mapped_column(String(80))
    resource_id:Mapped[str]=mapped_column(String(36),index=True)
    resource_type:Mapped[str]=mapped_column(String(40),default='job')
    timestamp:Mapped[str]=mapped_column(String(40),default=now)
    trace_id:Mapped[str]=mapped_column(String(36),default=uid)
    payload:Mapped[dict]=mapped_column(JSON)
class Outbox(Base):
    __tablename__='job_outbox'
    job_id:Mapped[str]=mapped_column(ForeignKey('jobs.id',ondelete='RESTRICT'),primary_key=True)
    dispatched:Mapped[int]=mapped_column(Integer,default=0)
class Command(Base):
    __tablename__='robot_commands'
    command_id:Mapped[str]=mapped_column(String(160),primary_key=True)
    execution_id:Mapped[str]=mapped_column(ForeignKey('resources.id',ondelete='RESTRICT'))
    digest:Mapped[str]=mapped_column(String(64))
    result:Mapped[dict]=mapped_column(JSON,default=dict)
class Reservation(Base):
    __tablename__='instance_reservations'
    key:Mapped[str]=mapped_column(String(160),primary_key=True)
    execution_id:Mapped[str]=mapped_column(ForeignKey('resources.id',ondelete='RESTRICT'))
def dump(r):
    return {c.name:getattr(r,c.name) for c in r.__table__.columns}
def event(db,typ,rid,payload,kind='job'):
    db.add(Event(event_type=typ,resource_id=rid,resource_type=kind,payload=payload))
def init():Base.metadata.create_all(engine)
