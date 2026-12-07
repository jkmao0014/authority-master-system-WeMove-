const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');
const load = file => import(pathToFileURL(path.join(root, file)));
const input = () => ({...JSON.parse(fs.readFileSync(path.join(root, 'output/gnn-all-actions/v1/report.json'))).kits[0].input,
    minimumLayers: 1, maxLayers: 1});

test('surface filter retains every functional model and constrains the complete witness to the upper plane', async () => {
    const {surfaceModes} = await load('scripts/lib/single-layer-long-sampler.mjs');
    const {applyR} = await load('algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs');
    const modes = surfaceModes();
    assert.deepEqual([...new Set(modes.map(mode => mode.model))].sort((a,b)=>Number(a)-Number(b)), Array.from({length:11},(_,i)=>String(i+2)));
    assert(modes.every(mode => mode.localPoints.every(point => Math.abs(applyR(mode.r, point)[2] - 24) < .02)));
});

test('surface alignment agrees with independent lattice-cell enumeration at an ordinary and boundary root', async () => {
    const {surfaceModes, surfaceProposals} = await load('scripts/lib/single-layer-long-sampler.mjs');
    const {worldPort} = await load('algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs');
    const modes = surfaceModes(), same = (a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<.00002;
    const mode = modes.find(mode => mode.model === '2' && JSON.stringify(mode.r)==='[[1,0,0],[0,1,0],[0,0,1]]' && mode.input==='x-:2' && mode.output==='x+:2');
    assert(mode);
    for (const x of [312,552]) {
        const entity = {id:'start',model:'2',r:mode.r,center_mm:[x,-312,24]};
        const state = {inventory:Object.fromEntries(Object.entries(input().inventory).map(([m,n])=>[m.slice(0,-4),n])),
            entities:[entity],visits:[{id:'start',input:mode.input,output:mode.output}]};
        const out = worldPort(entity, mode.output), expected = [];
        // Enumerate ground cells rather than solve a proposed alignment and reuse its pruning.
        for(let cx=24;cx<=552;cx+=48)for(let cy=-24;cy>=-552;cy-=48)for(const candidate of modes){
            if(candidate.model==='2')continue; // only one2 is in this actual kit
            const body={model:candidate.model,r:candidate.r,center_mm:[cx,cy,24]};
            const port=worldPort(body,candidate.input);
            if(same(port.position_mm,out.position_mm)&&same(port.normal,out.normal.map(v=>-v)))expected.push(candidate.id+':'+[cx,cy,24]);
        }
        const actual=surfaceProposals(state,{cols:12,rows:12},modes).map(p=>p.modeId+':'+p.entity.center_mm);
        assert.deepEqual(actual.sort(),expected.sort());
    }
});

test('seeded walks can return long legal candidates with no neural scoring and no stock padding', async () => {
    const {createSingleLayerSampler} = await load('scripts/lib/single-layer-long-sampler.mjs');
    const {installExactQueryCache} = await load('algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs');
    installExactQueryCache();
    const sampler = createSingleLayerSampler(input());
    const result = sampler.walk({seed:20261119,rootIndex:0,targetBodies:10,maximumAttempts:256});
    assert(result.candidate);
    assert(result.counts.functionalEntities>=10);
    assert.equal(result.counts.supportEntities,0);
    assert(result.candidate.plan.entities.every(entity=>entity.center_mm[2]===24));
    const again = sampler.walk({seed:20261119,rootIndex:0,targetBodies:10,maximumAttempts:256});
    assert.equal(again.physicalKey,result.physicalKey);
    assert.equal(sampler.stats.gnnCalls,0);
});
