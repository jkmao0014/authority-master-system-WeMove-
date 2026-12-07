// P52 bounded static path enumeration. No physics, labels or learned model.
import { canonicalLoopTurns } from './structural-coverage-pilot.mjs';
import { canonicalTurns,fingerprint,SEED } from './extended-scope-data-protocol.mjs';

const dirs=[[1,0],[0,1],[-1,0],[0,-1]];
export const SEARCH_LIMITS=Object.freeze({maximumExpanded:1200000,maximumPaths:24000,maximumPerShape:24,
    upperLengths:[18,20],maximumRoots:64,maximumGraphAttempts:2400,maximumDropPrograms:20000});
const word=path=>path.filter(p=>p.from!==p.to).map(p=>(p.to-p.from+4)%4===1?'R':'L').join('');
// A seeded PRNG changes deterministic traversal order only, never split membership.
function rng(seed){let x=seed>>>0;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
export function enumerateLongReturns(limits=SEARCH_LIMITS){
    const random=rng(SEED),groups=new Map(),seen=new Set();let expanded=0,paths=0,ceiling=limits.maximumExpanded;
    const occupied=new Set(['8,8','8,7','9,7','10,7','11,7']),initial=[{col:8,row:8,from:3,to:3},{col:8,row:7,from:3,to:2}];
    function visit(col,row,incoming,path,length){
        if(expanded>=ceiling||paths>=limits.maximumPaths)return;expanded++;
        if(col<1||row<1||col>16||row>16||occupied.has(col+','+row))return;
        if(col===8&&row===9){if(incoming!==3||path.length+1!==length)return;
            const p=[...path,{col,row,from:3,to:3,drop:true}],key=canonicalLoopTurns(word(p)),identity=JSON.stringify(p);
            if(seen.has(identity))return;seen.add(identity);paths++;
            if(!groups.has(key))groups.set(key,[]);if(groups.get(key).length<limits.maximumPerShape)groups.get(key).push(p);return;}
        const distance=Math.abs(col-8)+Math.abs(row-9);
        if(path.length+distance+1>length||path.length>=length-1)return;
        occupied.add(col+','+row);
        // Shuffle only the three registered non-reversing directions.
        const deltas=[0,1,3];for(let i=2;i>0;i--){const j=Math.floor(random()*(i+1));[deltas[i],deltas[j]]=[deltas[j],deltas[i]];}
        for(const delta of deltas){const to=(incoming+delta)%4;path.push({col,row,from:incoming,to});
            visit(col+dirs[to][0],row+dirs[to][1],to,path,length);path.pop();}
        occupied.delete(col+','+row);
    }
    // Equal per-length deterministic budgets; no short-route-first exhaustion.
    for(let i=0;i<limits.upperLengths.length;i++){
        ceiling=Math.floor(limits.maximumExpanded*(i+1)/limits.upperLengths.length);
        visit(7,7,2,[...initial],limits.upperLengths[i]);
        if(expanded>=limits.maximumExpanded)break;
    }
    return{expanded,paths,groups:[...groups].sort(([a],[b])=>fingerprint([SEED,a]).localeCompare(fingerprint([SEED,b]))),
        budgetExhausted:expanded>=limits.maximumExpanded,limits};
}

export function enumerateLongDrops(limits=SEARCH_LIMITS){
    const random=rng(SEED^0x51d00),groups=new Map();let attempted=0;
    function program(length,start,blocked){
        let[col,row,d]=start;const cells=new Set(blocked),steps=[];
        for(let j=0;j<length;j++){
            const choices=[0,1,3].map(delta=>({delta,to:(d+delta)%4,rank:random()})).sort((a,b)=>a.rank-b.rank);
            const choice=choices.find(c=>{const x=col+dirs[c.to][0],z=row+dirs[c.to][1];
                return x>=1&&z>=1&&x<=16&&z<=16&&!cells.has(x+','+z);});
            if(!choice)return null;
            cells.add(col+','+row);steps.push(choice.delta===0?'S':choice.delta===1?'R':'L');
            d=choice.to;col+=dirs[d][0];row+=dirs[d][1];
        }
        return{word:steps.join(''),col,row,d,cells};
    }
    // Fixed before any labels: 4 straight, upper program, 11, ground receiver, lower program, straight, MK.
    for(let i=0;i<limits.maximumDropPrograms;i++){
        const u=4+2*(i%4),l=6+Math.floor(i/4)%9;
        if(u+l+5>24)continue;
        attempted++;const upper=program(u,[9,8,0],['8,8']);if(!upper||upper.d!==0)continue;
        const receiver=[upper.col+1,upper.row,0];
        if(upper.cells.has(receiver[0]+','+receiver[1]))continue;
        const lower=program(l,[receiver[0]+1,receiver[1],0],[receiver[0]+','+receiver[1]]);if(!lower)continue;
        const upperWord=upper.word,lowerWord=lower.word,key=canonicalTurns((upperWord+lowerWord).replaceAll('S',''));
        if(!groups.has(key))groups.set(key,[]);
        const values=groups.get(key),p={upperWord,lowerWord};if(values.length<limits.maximumPerShape&&!values.some(v=>JSON.stringify(v)===JSON.stringify(p)))values.push(p);
    }
    return{attempted,groups:[...groups].sort(([a],[b])=>fingerprint([SEED,a]).localeCompare(fingerprint([SEED,b]))),limits};
}
