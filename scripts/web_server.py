"""Local static server and same-origin development proxy. Not a production server."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
import http.client,os
ROOT=Path(__file__).resolve().parents[1]
class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "application/javascript", ".js": "application/javascript", ".wasm": "application/wasm"}
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT/'apps/web/public'),**kwargs)
    def proxy(self):
        conn=http.client.HTTPConnection('127.0.0.1',int(os.getenv('API_PORT','8000')),timeout=750 if self.path.startswith(('/api/v1/gnn/compare','/api/v1/gnn/design')) else 200 if self.path.startswith('/api/v1/gnn/') else 65)
        try:
            length=int(self.headers.get('Content-Length',0));body=self.rfile.read(length) if length else None
            headers={k:v for k,v in self.headers.items() if k.lower() not in ['host','connection','transfer-encoding']}
            conn.request(self.command,self.path,body=body,headers=headers);res=conn.getresponse();self.send_response(res.status)
            for k,v in res.getheaders():
                if k.lower() not in ['connection','transfer-encoding']:self.send_header(k,v)
            self.end_headers()
            if 'text/event-stream' in res.getheader('Content-Type',''):
                while chunk:=res.read1(4096):self.wfile.write(chunk);self.wfile.flush()
            else:self.wfile.write(res.read())
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as exc:
            try:self.send_error(502,str(exc))
            except (BrokenPipeError,ConnectionResetError):pass
        finally:conn.close()
    def do_GET(self):
        if self.path.startswith(('/api/','/openapi.json','/docs')):return self.proxy()
        if self.path.split('?')[0]=='/demo':
            content=(ROOT/'wemove-demo.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content);return
        return super().do_GET()
    def do_POST(self):self.proxy()
    def do_PATCH(self):self.proxy()
    def do_DELETE(self):self.proxy()
if __name__=='__main__':
    port=int(os.getenv('WEB_PORT','5173'));print(f'WEMOVE http://127.0.0.1:{port}',flush=True);ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
