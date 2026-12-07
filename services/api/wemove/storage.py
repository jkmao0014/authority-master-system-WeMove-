"""Content-addressed immutable artifact storage; local or S3/MinIO backend."""
from __future__ import annotations
import hashlib,os,tempfile
from .db import DATA,Resource,dump
class ArtifactStore:
    def __init__(self):
        self.root=DATA/'objects';self.root.mkdir(exist_ok=True)
        self.bucket=os.getenv('S3_BUCKET','wemove');self.s3=None
        if os.getenv('S3_ENDPOINT'):
            import boto3
            self.s3=boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT'],aws_access_key_id=os.environ['S3_ACCESS_KEY'],aws_secret_access_key=os.environ['S3_SECRET_KEY'])
            try:self.s3.head_bucket(Bucket=self.bucket)
            except Exception:self.s3.create_bucket(Bucket=self.bucket)
    def put(self,db,content:bytes,media:str,name:str,project_id:str|None=None,job_id:str|None=None):
        digest=hashlib.sha256(content).hexdigest();key=f'{digest[:2]}/{digest}'
        if self.s3:self.s3.put_object(Bucket=self.bucket,Key=key,Body=content,ContentType=media)
        else:
            p=self.root/key;p.parent.mkdir(exist_ok=True)
            if not p.exists():
                fd,tmp=tempfile.mkstemp(dir=p.parent)
                with os.fdopen(fd,'wb') as f:f.write(content)
                os.replace(tmp,p)
        r=Resource(kind='artifacts',project_id=project_id,name=name,status='published',data={'sha256':digest,'size_bytes':len(content),'media_type':media,'object_key':key,'source_job_id':job_id,'schema_version':'artifact@1'})
        db.add(r);db.flush()
        return {'artifact_id':r.id,**r.data,'name':name,'url':f'/api/v1/artifacts/{r.id}/download'}
    def get(self,key:str)->bytes:
        if self.s3:return self.s3.get_object(Bucket=self.bucket,Key=key)['Body'].read()
        p=(self.root/key).resolve()
        if not p.is_relative_to(self.root.resolve()):raise ValueError('invalid object key')
        return p.read_bytes()
STORE=None
def store():
    global STORE
    if STORE is None:STORE=ArtifactStore()
    return STORE
