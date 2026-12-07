// Local platform adapter. Reuses the frozen web inference and scheme exporter.
import http from 'node:http';
import {platformWebApi} from './lib/platform-web-v14.mjs';
const port=Number(process.env.GNN_PORT||8091);
if(!Number.isInteger(port)||port<1024||port>65535)throw Error('invalid GNN_PORT');
const allowed=new Set(['/api/platform-gnn/model','/api/platform-gnn/design','/api/platform-gnn/scheme','/api/platform-gnn/compare']);
const jsonResponse=(r,s,v)=>{r.writeHead(s,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});r.end(JSON.stringify(v));};
const readJsonBody=async(req,limit)=>{let size=0;const chunks=[];for await(const b of req){size+=b.length;if(size>limit)throw Error('请求体过大');chunks.push(b);}return JSON.parse(Buffer.concat(chunks).toString('utf8'));};
const server=http.createServer(async(req,res)=>{
 try{
  const url=new URL(req.url,'http://127.0.0.1');
  if(req.method==='GET'&&url.pathname==='/health')return jsonResponse(res,200,{service:'platform-gnn-v1'});
  if(!allowed.has(url.pathname))return jsonResponse(res,404,{error:'未知GNN入口'});
  await platformWebApi(req,res,url,{jsonResponse,readJsonBody});
 }catch(e){if(!res.destroyed)jsonResponse(res,400,{error:e.message});}
});
server.requestTimeout=200000;
server.listen(port,'127.0.0.1',()=>console.log(`Platform GNN http://127.0.0.1:${port}`));
