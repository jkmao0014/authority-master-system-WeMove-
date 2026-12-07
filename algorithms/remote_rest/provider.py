"""Optional adapter boundary. Administrators configure an allow-listed endpoint, never a browser URL."""
import os
from urllib.parse import urlparse
import httpx
from wemove.contracts import AlgorithmResult
from algorithms.mock.provider import BaseAlgorithmProvider
class RemoteRESTProvider(BaseAlgorithmProvider):
    def __init__(self,endpoint:str,token:str):
        allowed=os.getenv('ALGORITHM_ALLOWED_HOSTS','').split(',')
        u=urlparse(endpoint)
        if u.scheme!='https' or u.hostname not in allowed or u.username or u.password:raise ValueError('Endpoint must be HTTPS and explicitly allow-listed')
        self.endpoint=endpoint.rstrip('/');self.token=token
    def metadata(self):return {'name':'Remote REST adapter','version':'1.0.0','execution_mode':'real','configured':True}
    def validate(self,r):
        if r.job_type.startswith('robot.'):raise ValueError('Robot motion cannot use the algorithm REST adapter')
    def run(self,r,context):
        self.validate(r);context.progress(10,'调用已审核的远程算法接口')
        with httpx.Client(timeout=120,follow_redirects=False) as c:
            response=c.post(self.endpoint+'/run',json=r.model_dump(),headers={'Authorization':'Bearer '+self.token});response.raise_for_status();return AlgorithmResult.model_validate(response.json())
