import os
from celery import Celery
from wemove.jobs import execute
app=Celery('wemove',broker=os.environ['REDIS_URL'])
app.conf.update(task_acks_late=True,worker_prefetch_multiplier=1,task_reject_on_worker_lost=False,task_default_queue='cpu')
@app.task(name='wemove.execute',acks_late=True)
def execute_task(job_id):execute(job_id)
