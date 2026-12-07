const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');const root=path.resolve(__dirname,'../..');
const load=()=>import(pathToFileURL(path.join(root,'scripts/lib/single-layer-topology-sampler.mjs')));
test('topology DFS equals an independent full ternary-word oracle on a small bounded grid',async()=>{
    const {enumeratePrograms}=await load(),expected=[];
    // Independent oracle enumerates all complete words, then checks their cells; no DFS pruning is reused.
    for(let word=0;word<3**5;word++){
        let value=word,symbols=['S'];for(let i=0;i<5;i++){symbols.push(['S','L','R'][value%3]);value=Math.floor(value/3);}
        if(symbols.filter(x=>x==='S').length>4||symbols.filter(x=>x!=='S').length>3)continue;
        let x=3,y=3,dx=0,dy=-1;const seen=new Set(['3,3']);let valid=true;
        for(const symbol of symbols){if(symbol==='L')[dx,dy]=[dy,-dx];if(symbol==='R')[dx,dy]=[-dy,dx];x+=dx;y+=dy;
            if(x<0||x>=6||y<0||y>=6||seen.has(x+','+y)){valid=false;break;}seen.add(x+','+y);}
        if(valid)expected.push(symbols.join(''));
    }
    const actual=enumeratePrograms({totalBodies:7,cols:6,rows:6,capacity:{straight:4,curve:3}});
    assert.deepEqual(actual.programs.sort(),expected.sort());assert(expected.length>0);
});
test('topology allocation preserves the full original mesh check, stock and path program',async()=>{
    const {createTopologySampler,enumeratePrograms,programForPlan}=await load();
    const {installExactQueryCache}=await import(pathToFileURL(path.join(root,'algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs')));installExactQueryCache();
    const input=JSON.parse(fs.readFileSync(path.join(root,'output/gnn-all-actions/v1/report.json'))).kits[0].input;
    const sampler=createTopologySampler(input),space=enumeratePrograms({totalBodies:12,capacity:sampler.capacity});
    const result=sampler.fill(space.programs[Math.floor(space.programs.length/2)],{seed:20261119});
    assert(result.candidate);assert(result.candidate.evidence.clearance.passed);assert.equal(result.counts.totalEntities,12);
    assert.equal(programForPlan(result.candidate.plan),result.program);assert.equal(result.counts.supportEntities,0);
    const again=sampler.fill(result.program,{seed:20261119});assert.equal(result.physicalKey,again.physicalKey);
});
