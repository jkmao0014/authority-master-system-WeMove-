import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {FEATURE_VERSION,MULTIDROP_VERSION} from './lib/gravity-action-graph-v1.mjs';
import {PROJECT_ROOT,sha} from './lib/platform-simulation.mjs';

const root=resolve(PROJECT_ROOT,'../..');
const output=resolve(process.argv[2]??resolve(root,'output/gravity-start-gcn-v2-ablation'));
const two=resolve(root,'output/gravity-start-dataset-v3');
const three=resolve(root,'output/gravity-start-three-layer-gnn-v2');
const names=['train','validation','test'];
const data={two:{},three:{}};
const save=(file,rows)=>{
    const contents=rows.map(r=>JSON.stringify(r)).join('\n')+'\n';
    writeFileSync(resolve(output,file),contents);
    return sha(contents);
};
const parse=contents=>contents.trim().split(/\r?\n/).map(JSON.parse);

function convert({graph,...row}){
    assert.equal(graph.version,FEATURE_VERSION);
    const firstCatch=new Set();
    for(const [from,to,type] of graph.edges){
        if(type!==2&&type!==4)continue;
        const descent=graph.nodes[from][19]-graph.nodes[to][19];
        assert.equal(descent,type===4?1:0,'legacy track link must match actual height');
        if(type===4)firstCatch.add(to);
    }
    const nodes=graph.nodes.map((node,i)=>{
        assert.equal(node.length,42);
        return [...node,Number(firstCatch.has(i)),0];
    });
    return {...row,graph:{...graph,version:MULTIDROP_VERSION,nodes}};
}

const expected={two:{train:1091,validation:29,test:71},three:{train:609,validation:126,test:131}};
const source={two:{},three:{}},allLayouts=new Set();
for(const [name,dir] of [['two',two],['three',three]]){
    for(const split of names){
        const contents=readFileSync(resolve(dir,split+'.jsonl'),'utf8');
        const rows=parse(contents);
        const labels=rows.flatMap(r=>r.labels).filter(Boolean);
        assert.equal(labels.length,expected[name][split]);
        for(const {layout} of labels){
            assert(!allLayouts.has(layout),'a labeled layout appears in multiple source splits');
            allLayouts.add(layout);
        }
        const updated=name==='two'?rows.map(convert):rows;
        assert.deepEqual(updated.map(r=>[r.parentKey,r.labels]),rows.map(r=>[r.parentKey,r.labels]));
        assert(updated.every(r=>r.graph.version===MULTIDROP_VERSION));
        data[name][split]=updated;
        source[name][split]={sha256:sha(contents),rows:rows.length,labeledActions:labels.length,
            successes:labels.filter(r=>r.reached).length};
    }
}

for(const dir of ['data/two-only','data/joint','evaluation'])mkdirSync(resolve(output,dir),{recursive:true});
const files={};
for(const split of names){
    files['data/two-only/'+split+'.jsonl']=save('data/two-only/'+split+'.jsonl',
        split==='train'?data.two.train:[...data.two[split],...data.three[split]]);
    files['data/joint/'+split+'.jsonl']=save('data/joint/'+split+'.jsonl',[...data.two[split],...data.three[split]]);
    if(split!=='train'){
        assert.equal(files['data/two-only/'+split+'.jsonl'],files['data/joint/'+split+'.jsonl']);
        for(const name of ['two','three']){
            const path='evaluation/'+name+'-'+split+'.jsonl';
            files[path]=save(path,data[name][split]);
        }
    }
}
const manifest={version:MULTIDROP_VERSION,source,files};
writeFileSync(resolve(output,'data-manifest.json'),JSON.stringify(manifest,null,2)+'\n');
console.log(JSON.stringify(source));

