"""Start platform services and the platform-owned GNN; Ctrl+C stops children.
Requires Python dependencies and Node. Uses prebuilt frontend/codec files.
"""
from pathlib import Path
import os,sys,subprocess,time,signal,shutil,urllib.request,socket
ROOT=Path(__file__).resolve().parents[1]
def load_env():
    env=os.environ.copy()
    path=ROOT/'.env'
    if path.exists():
        for raw in path.read_text().splitlines():
            raw=raw.strip()
            if not raw or raw.startswith('#') or '=' not in raw:continue
            key,val=raw.split('=',1);env.setdefault(key.strip(),val.strip().strip('"\''))
    env['PYTHONPATH']=os.pathsep.join(map(str,[ROOT/'services/api',ROOT/'packages/wemove-codes',ROOT/'packages/python-sdk',ROOT]))
    env.setdefault('TASK_MODE','local');env.setdefault('PYTHONUTF8','1')
    env.setdefault('WEMOVE_BULLET_PYTHON', sys.executable)
    return env
if __name__=='__main__':
    if not shutil.which('node'):sys.exit('Node.js is required. Install Node.js 22 or newer.')
    def request_stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, request_stop)
    env=load_env();api=env.get('API_PORT','8000');geo=env.get('GEOMETRY_PORT','8011');gate=env.get('GATEWAY_PORT','8012');web=env.get('WEB_PORT','5173')
    env.setdefault('GEOMETRY_URL',f'http://127.0.0.1:{geo}');env.setdefault('GATEWAY_URL',f'http://127.0.0.1:{gate}')
    commands=[('geometry',['node','services/geometry-worker/server.cjs']),('gateway',[sys.executable,'-m','uvicorn','app:app','--app-dir','services/robot-gateway','--host','127.0.0.1','--port',gate]),('api',[sys.executable,'-m','uvicorn','wemove.main:app','--host','127.0.0.1','--port',api]),('web',[sys.executable,'scripts/web_server.py'])]
    gnn_root=ROOT/'algorithms/track_gnn'
    gnn_port=env.setdefault('GNN_PORT','8091')
    if (gnn_root/'service.mjs').is_file():
        gnn_python=ROOT/('.venv-gnn/Scripts/python.exe' if os.name=='nt' else '.venv-gnn/bin/python')
        if not gnn_python.is_file():
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/setup_gnn.py')],cwd=ROOT,env=env,check=True)
        commands.append(('gnn',['node',str(gnn_root/'service.mjs')]))
    else:print('平台 GNN 模块未安装。',flush=True)
    ports=[geo,gate,api,web]+([gnn_port] if len(commands)==5 else [])
    occupied=[]
    for port in ports:
        with socket.socket() as probe:
            probe.settimeout(.2)
            if probe.connect_ex(('127.0.0.1',int(port)))==0:occupied.append(str(port))
    if occupied:sys.exit(f'端口已被占用：{", ".join(occupied)}。若平台已启动，直接打开 http://127.0.0.1:{web} ，无需重复启动。')
    logs=ROOT/'.local-data/logs';logs.mkdir(parents=True,exist_ok=True);children=[];handles=[]
    try:
        for name,command in commands:
            f=open(logs/(name+'.log'),'a');handles.append(f)
            children.append(subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=f))
        for attempt in range(60):
            for child in children:
                if child.poll() is not None:raise RuntimeError('A service exited. Inspect .local-data/logs/. Check for occupied ports.')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{api}/api/v1/health',timeout=1) as response:
                    if response.status==200:
                        if len(commands)==5:
                            with urllib.request.urlopen(f'http://127.0.0.1:{gnn_port}/health',timeout=1) as gnn_response:
                                if gnn_response.status!=200:continue
                        break
            except Exception:time.sleep(.5)
        else:raise RuntimeError('API startup health check timed out. Inspect logs.')
        print(f'模块化 Sim2Real 平台：http://127.0.0.1:{web}\nAPI：http://127.0.0.1:{api}/docs\nGNN自动设计：{"已启用" if len(commands)==5 else "未配置"}\n硬件连接：关闭。\n按 Ctrl+C 停止。',flush=True)
        while True:
            if any(c.poll() is not None for c in children):raise RuntimeError('A service stopped; see logs.')
            time.sleep(1)
    except KeyboardInterrupt:print('\n正在停止本地服务…')
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        for child in children:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill()
        for handle in handles:handle.close()
