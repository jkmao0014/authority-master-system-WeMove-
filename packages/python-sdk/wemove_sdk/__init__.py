"""Synchronous HTTP SDK for the modular Sim2Real platform."""
from __future__ import annotations
from typing import Any
import time,uuid
import httpx
class Record(dict):
    def __getattr__(self,key):
        try:return self[key]
        except KeyError as exc:raise AttributeError(key) from exc

def record(value):
    if isinstance(value,dict):return Record({k:record(v) for k,v in value.items()})
    if isinstance(value,list):return [record(v) for v in value]
    return value
class WemoveError(RuntimeError):
    def __init__(self,message:str,code:str='SDK_ERROR',payload:dict|None=None):super().__init__(message);self.code=code;self.payload=payload
class Jobs:
    def __init__(self,client):self.client=client
    def create(self,project_id:str,job_type:str,inputs:dict|None=None,parameters:dict|None=None,seed:int=42,algorithm_version_id:str='mock@1.0',idempotency_key:str|None=None):
        return self.client.request('POST','/jobs',{'project_id':project_id,'job_type':job_type,'inputs':inputs or {},'parameters':parameters or {},'seed':seed,'algorithm_version_id':algorithm_version_id},idempotency_key or str(uuid.uuid4()))
    def get(self,job_id:str):return self.client.request('GET','/jobs/'+job_id)
    def cancel(self,job_id:str):return self.client.request('POST','/jobs/'+job_id+'/cancel')
    def wait(self,job_id:str,timeout_s:float=120,poll_s:float=.3):
        if timeout_s<=0 or poll_s<=0:raise ValueError('timeout_s and poll_s must be positive')
        deadline=time.monotonic()+timeout_s
        while time.monotonic()<deadline:
            job=self.get(job_id)
            if job.status=='succeeded':return job
            if job.status in ('failed','canceled'):
                error=job.get('error') or {};raise WemoveError(error.get('message',job.status),error.get('code',job.status),job)
            time.sleep(min(poll_s,max(0,deadline-time.monotonic())))
        raise TimeoutError(f'Wait timed out for {job_id}; query its status before resubmitting. The task was not automatically canceled.')
class Projects:
    def __init__(self,c):self.c=c
    def create(self,name:str,description:str=''):return self.c.request('POST','/projects',{'name':name,'description':description})
    def list(self):return self.c.request('GET','/projects')
class Codes:
    def __init__(self,c):self.c=c
    def decode(self,scheme:str='numeric_v1',value:str='',**context):return self.c.request('POST','/block-codes/decode',{'scheme':scheme,'value':value,**context})
    def encode(self,spec:dict):return self.c.request('POST','/block-codes/encode',spec)
class Geometry:
    def __init__(self,c):self.c=c
    def ensure(self,project_id:str,geometry_code:str,output_profile:str='standard'):return self.c.request('POST','/geometry/ensure',{'project_id':project_id,'geometry_code':geometry_code,'output_profile':output_profile},str(uuid.uuid4()))
    def wait_ready(self,handle:dict,timeout_s:float=120):
        if handle.get('job_id'):
            job=self.c.jobs.wait(handle['job_id'],timeout_s);return job.result.outputs
        return handle
class WemoveClient:
    def __init__(self,base_url:str,token:str='',timeout_s:float=30):
        self.http=httpx.Client(base_url=base_url.rstrip('/')+'/api/v1',headers={'Authorization':'Bearer '+token} if token else {},timeout=timeout_s,trust_env=False)
        self.projects=Projects(self);self.codes=Codes(self);self.geometry=Geometry(self);self.jobs=Jobs(self)
        self.source_codes=SourceCodeAPI(self);self.track_schemes=TrackSchemeAPI(self);self.marbles=MarbleAPI(self);self.assembly_ai=AssemblyAIAPI(self);self.block_center=BlockCenterAPI(self);self.block_kits=BlockKitAPI(self)
    def request(self,method:str,path:str,body:dict|None=None,idempotency_key:str|None=None):
        response=self.http.request(method,path,json=body,headers={'Idempotency-Key':idempotency_key} if idempotency_key else {})
        try:payload=response.json()
        except ValueError as exc:raise WemoveError('Non-JSON API response',str(response.status_code)) from exc
        if response.is_error or 'error' in payload:
            error=payload.get('error',{});raise WemoveError(error.get('message',response.text[:200]),error.get('code',str(response.status_code)),payload)
        return record(payload['data'])
    def close(self):self.http.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class ResourceAPI:
    def __init__(self, client, path): self.client=client; self.path=path
    def create(self, **body): return self.client.request('POST', '/'+self.path, body, str(uuid.uuid4()))

class SourceCodeAPI(ResourceAPI):
    def __init__(self,c):super().__init__(c,'source-codes')
    def decode(self,value,body='full'):return self.client.request('POST','/source-codes/decode',{'value':value,'body':body})
    def encode(self,spec):return self.client.request('POST','/source-codes/encode',spec)
class TrackSchemeAPI(ResourceAPI):
    def __init__(self,c):super().__init__(c,'track-schemes')
    def list(self,project_id):
        from urllib.parse import quote
        return self.client.request('GET','/track-schemes?project_id='+quote(project_id,safe=''))
    def update(self,id,name,data,expected_version):return self.client.request('PATCH','/track-schemes/'+id,{'name':name,'data':data,'expected_version':expected_version})
    def validate(self,scheme):return self.client.request('POST','/track-schemes/validate',{'scheme':scheme})
class MarbleAPI(ResourceAPI):
    def __init__(self,c):super().__init__(c,'marble-simulation-jobs')
    def simulate(self,project_id,scheme):return self.create(project_id=project_id,scheme=scheme)
class AssemblyAIAPI(ResourceAPI):
    def __init__(self,c):super().__init__(c,'assembly-ai-jobs')
    def generate(self,**request):return self.create(**request)


class BlockCenterAPI(ResourceAPI):
    def __init__(self,c):super().__init__(c,'block-center')
    def list(self,project_id,include_archived=False):
        from urllib.parse import urlencode
        rows=[];page=1
        while True:
            query=urlencode({'project_id':project_id,'include_archived':str(include_archived).lower(),'page_size':500,'page':page})
            batch=self.client.request('GET','/block-center?'+query);rows.extend(batch)
            if len(batch)<500:return rows
            page+=1
    def update(self,id,name,data,expected_version):
        return self.client.request('PATCH','/block-center/'+id,{'name':name,'data':data,'expected_version':expected_version})
    def archive(self,id,expected_version):
        return self.client.request('DELETE','/block-center/'+id+'?expected_version='+str(expected_version))
    def restore(self,id,expected_version):
        return self.client.request('POST','/block-center/'+id+'/restore',{'expected_version':expected_version})
    def versions(self,id):return self.client.request('GET','/block-center/'+id+'/versions')


class BlockKitAPI(BlockCenterAPI):
    def __init__(self,c):ResourceAPI.__init__(self,c,'block-kits')
    def list(self,project_id,include_archived=False):
        from urllib.parse import urlencode
        rows=[];page=1
        while True:
            query=urlencode({'project_id':project_id,'include_archived':str(include_archived).lower(),'page_size':500,'page':page})
            batch=self.client.request('GET','/block-kits?'+query);rows.extend(batch)
            if len(batch)<500:return rows
            page+=1
    def update(self,id,name,data,expected_version):
        return self.client.request('PATCH','/block-kits/'+id,{'name':name,'data':data,'expected_version':expected_version})
    def snapshot(self,id):return self.client.request('POST','/block-kits/'+id+'/snapshot')
    def archive(self,id,expected_version):return self.client.request('DELETE','/block-kits/'+id+'?expected_version='+str(expected_version))
    def restore(self,id,expected_version):return self.client.request('POST','/block-kits/'+id+'/restore',{'expected_version':expected_version})
    def versions(self,id):return self.client.request('GET','/block-kits/'+id+'/versions')
