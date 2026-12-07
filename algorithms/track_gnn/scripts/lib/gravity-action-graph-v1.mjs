import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {resolve} from 'node:path';
import {sha,stable,PROJECT_ROOT as root} from './platform-simulation.mjs';
import {worldPort} from './rendered-two-layer-plans-v1.mjs';

export const FEATURE_VERSION='gravity-shared-action-graph-v1';
export const MULTIDROP_VERSION='gravity-shared-action-graph-v2';
const models=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
const pose=body=>[body.model,body.center_mm.map(x=>Math.round(x*1e5)/1e5),body.r];
const quarterTurns=[
    [[1,0,0],[0,1,0],[0,0,1]],[[0,-1,0],[1,0,0],[0,0,1]],
    [[-1,0,0],[0,-1,0],[0,0,1]],[[0,1,0],[-1,0,0],[0,0,1]],
];

export function geometryKey(plan) {
    const byId=new Map(plan.entities.map(e=>[e.id,e]));
    const origin=byId.get(plan.visits[0].id).center_mm;
    const rotate=(matrix,vector)=>matrix.map(row=>row.reduce((sum,x,i)=>sum+x*vector[i],0));
    const keys=quarterTurns.map(r=>{
        const body=e=>[e.model,rotate(r,e.center_mm.map((x,i)=>Math.round((x-origin[i])*1e4))),
            r.map(row=>e.r[0].map((_,k)=>row.reduce((sum,x,i)=>sum+x*e.r[i][k],0)))];
        const visits=plan.visits.map(v=>[body(byId.get(v.id)),v.input,v.output??null]);
        return stable([plan.entities.map(body).map(stable).sort(),visits]);
    });
    return sha(keys.sort()[0]);
}

const withoutLast=state=>{
    const visits=state.visits.slice(0,-1), last=state.visits.at(-1);
    return {...state,visits,entities:visits.some(v=>v.id===last.id)?state.entities:state.entities.filter(e=>e.id!==last.id)};
};

export function groupGravityCandidates(rows, {version=FEATURE_VERSION}={}) {
    if(![FEATURE_VERSION,MULTIDROP_VERSION].includes(version))throw Error('unsupported gravity graph version');
    const grouped=new Map();
    for(let i=0;i<rows.length;i++){
        const parent=rows[i].parent??withoutLast(rows[i].state);
        const key=stable([parent.entities.map(pose),parent.visits.map(v=>[v.id,v.input,v.output]),parent.inventory]);
        if(!grouped.has(key))grouped.set(key,{parent,indices:[]});
        grouped.get(key).indices.push(i);
    }
    return [...grouped.values()].map(({parent,indices})=>({indices,graph:buildGraph(parent,indices.map(i=>rows[i].state),version)}));
}

function buildGraph(parent,variants,version) {
    const multidrop=version===MULTIDROP_VERSION;
    const transition=(previous,body,priorDrops,index)=>{
        if(!multidrop)return index===1?1:0;
        if(!previous)return 0;
        if(previous.center_mm[2]-body.center_mm[2]<1)return 0;
        return priorDrops+1;
    };
    const trackLinks=(from,to,drop)=>{
        const relation=drop===0?2:drop===1?4:6;
        edgeRows.push([from,to,relation],[to,from,relation+1]);
    };
    const origin=parent.entities.find(e=>e.id===parent.visits[0].id).center_mm;
    const nodeRows=[],edgeRows=[],bodyMap=new Map(),actionMap=new Map(),choices=[];
    const local=point=>point.map((x,i)=>(x-origin[i])/48);
    const point=(body,port)=>port?worldPort(body,port):null;
    function node(kind,body,visit,index,drop=0){
        const enter=point(body,visit?.input),exit=point(body,visit?.output);
        const n=nodeRows.length;
        nodeRows.push([
            ...[0,1,2,3].map(k=>Number(k===kind)),
            ...models.map(m=>Number(body.model===m)),
            ...local(body.center_mm),...body.r.flat(),
            ...(enter?local(enter.position_mm):[0,0,0]),...(exit?local(exit.position_mm):[0,0,0]),
            ...(enter?.normal??[0,0,0]),...(exit?.normal??[0,0,0]),index/16,
            ...(multidrop?[Number(drop===1),Number(drop>=2)]:[]),
        ]);
        return n;
    }
    function bodyNode(body,placed){
        const key=stable([placed,pose(body)]);
        if(!bodyMap.has(key))bodyMap.set(key,node(placed?0:2,body,null,0));
        return bodyMap.get(key);
    }
    const prefixBodies=new Map(parent.entities.map(body=>[body.id,bodyNode(body,true)]));
    let last=null, previous=null, drops=0;
    for(const [i,visit] of parent.visits.entries()){
        const body=parent.entities.find(e=>e.id===visit.id);
        const drop=transition(previous,body,drops,i);
        const n=node(1,body,visit,i,drop),owner=prefixBodies.get(visit.id);
        edgeRows.push([owner,n,0],[n,owner,1]);
        if(last!==null)trackLinks(last,n,drop);
        if(drop)drops++;
        previous=body;
        last=n;
    }
    for(const state of variants){
        const visit=state.visits.at(-1),body=state.entities.find(e=>e.id===visit.id);
        const owner=bodyNode(body,prefixBodies.has(visit.id));
        // An explicit common parent can precede a compound move that adds a
        // track piece and a supporting piece. Keep the new support on that move.
        const supports=state.entities.filter(e=>e.id!==body.id&&!prefixBodies.has(e.id))
            .map(e=>bodyNode(e,false));
        const key=stable([owner,visit.input,visit.output,supports]);
        if(!actionMap.has(key)){
            const drop=transition(previous,body,drops,parent.visits.length);
            const n=node(3,body,visit,parent.visits.length,drop);
            edgeRows.push([owner,n,0],[n,owner,1]);
            trackLinks(last,n,drop);
            for(const support of supports)edgeRows.push([support,n,0],[n,support,1]);
            actionMap.set(key,n);
        }
        choices.push(actionMap.get(key));
    }
    const remaining=models.map(m=>(parent.inventory[m]-parent.entities.filter(e=>e.model===m).length)/4);
    return {version,nodes:nodeRows,edges:edgeRows,choices,context:[...remaining,parent.visits.length/16]};
}

export async function startGravityRanker(checkpoint) {
    const python=process.env.WEMOVE_GNN_PYTHON??resolve(root,'../../.venv-gnn',process.platform==='win32'?'Scripts/python.exe':'bin/python');
    const child=spawn(python,['-X','utf8','-u',resolve(root,'ml/gravity_joint_gnn_v1.py'),'serve',checkpoint],
        {cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']});
    let errorText='',waiting=null,ended=false;
    const lines=createInterface({input:child.stdout});
    function fail(error){
        ended=true;
        if(waiting){clearTimeout(waiting.timer);waiting.reject(error);waiting=null;}
    }
    child.stderr.setEncoding('utf8');
    child.stderr.on('data',data=>{errorText=(errorText+data).slice(-4000);});
    child.on('error',fail);
    child.stdin.on('error',fail);
    child.on('exit',code=>fail(Error('重力 GNN 进程退出 '+code+' '+errorText)));
    function readReply(send){
        return new Promise((resolve,reject)=>{
            if(ended)return reject(Error('重力 GNN 进程不可用'));
            if(waiting)return reject(Error('重力 GNN 已有评分请求'));
            waiting={resolve,reject,timer:setTimeout(()=>{fail(Error('重力 GNN 超时'));child.kill();},60000)};
            if(send)child.stdin.write(send+'\n');
        });
    }
    lines.on('line',line=>{
        if(!waiting)return;
        const reply=waiting;
        waiting=null;clearTimeout(reply.timer);
        try {
            const value=JSON.parse(line);
            if(value.error)throw Error(value.error);
            reply.resolve(value);
        } catch(error){reply.reject(error);}
    });
    let version;
    try {
        const ready=await readReply();
        version=ready.version;
        if(![FEATURE_VERSION,MULTIDROP_VERSION].includes(version))throw Error('重力 GNN 特征版本不一致');
    } catch(error){child.kill();lines.close();throw error;}
    return {
        async score(rows){
            const batch=groupGravityCandidates(rows,{version});
            const {scores}=await readReply(JSON.stringify({graphs:batch.map(x=>x.graph)}));
            const result=new Array(rows.length);
            if(scores.length!==batch.length)throw Error('重力 GNN 分组数量不符');
            for(const [i,group] of batch.entries()){
                if(scores[i].length!==group.indices.length)throw Error('重力 GNN 动作数量不符');
                group.indices.forEach((index,j)=>{result[index]=scores[i][j];});
            }
            return result;
        },
        close(){lines.close();child.stdin.end();child.kill();},
    };
}
