"""Run actual geometry and deterministic Mock texture/benchmark jobs.
Does not dispatch any robot command.
"""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'packages/python-sdk'),str(ROOT/'packages/wemove-codes')]
from wemove_sdk import WemoveClient
from wemove_codes import create,encode
with WemoveClient(os.getenv('WEMOVE_API_URL','http://127.0.0.1:8000'),os.getenv('WEMOVE_ADMIN_TOKEN','')) as client:
    project=client.projects.create(name='SDK 具身智能演示')
    block=client.codes.decode(value=encode(create()))
    handle=client.geometry.ensure(project.id,block.canonical_code)
    geometry=client.geometry.wait_ready(handle)
    texture=client.jobs.create(project.id,'texture.generate',{'geometry_code':block.canonical_code},{'resolution':128,'style':'oak'},seed=42)
    result=client.jobs.wait(texture.id)
    benchmark=client.jobs.create(project.id,'benchmark.run',parameters={'benchmark_type':'recognition_2d','dataset_version':'demo-synthetic@1','budget':60},seed=42)
    report=client.jobs.wait(benchmark.id)
    print('project_id:',project.id)
    print('geometry:',geometry)
    print('texture artifacts:',result.result.artifacts)
    print('Mock benchmark metrics:',report.result.metrics)
