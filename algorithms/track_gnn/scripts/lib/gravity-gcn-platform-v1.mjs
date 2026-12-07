import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {revision as physicsRevision} from '../../../../packages/marble-physics/bullet.mjs';
import {ARM,MODEL_ID as previousModelId,gravityModel,gravityInput,designGravity} from './gravity-start-search-v1.mjs';
import {designGravityThreeLayer,THREE_SEARCH_VERSION} from './gravity-three-layer-search-v1.mjs';
import {firstReceiverModels} from './verified-gravity-receivers-v1.mjs';
import {startGravityRanker} from './gravity-action-graph-v1.mjs';
import {PROJECT_ROOT as root,sha,stable} from './platform-simulation.mjs';

export {ARM};
export const GRAVITY_MODEL={
    modelId:'rendered-kit16-gravity-gcn-6238-v1',trainingSamples:6238,checkpoint:'ml/models/gravity-gcn-full-6238.pt',
};
const layers=[2,3];
const THREE_COMPLETION='zero-release-three-layer-gcn-with-landing-recovery-upright-source-v5';
const COMBINED_COMPLETION='zero-release-two-three-layer-gcn-upright-source-v7';
const THREE_LIMIT=6;
const TWO_MIN_BUDGET=12;
const THREE_MIN_BUDGET=36;
const SINGLE_DEFAULT_BUDGET=72;
const REDUCED_STAGE_TRIAL_LIMIT=6;

export const isGravityModel=modelId=>[GRAVITY_MODEL.modelId,previousModelId,
    'rendered-kit16-gravity-gcn-4580-v1','rendered-kit16-gravity-gcn-2586-v1',
    'rendered-kit16-gravity-gcn-layered-v1'].includes(modelId);

function publicModel(model){
    const {modelId,trainingSamples,checkpointSha256}=model;
    return {modelId,trainingSamples,checkpointSha256};
}

export function gravityGcnModel(model){
    const provenance=publicModel(model);
    return {...gravityModel(),...provenance,modelDisplayName:`零初速 · GCN ${model.trainingSamples} 条版`,architecture:'gcn',
        layerModels:{2:provenance,3:provenance},
        supportedLayers:layers,defaultMaxLayers:3,defaultBudget:SINGLE_DEFAULT_BUDGET,
        combinedLayers:{defaultBudget:SINGLE_DEFAULT_BUDGET*2,minimumBudget:TWO_MIN_BUDGET+THREE_MIN_BUDGET},
        defaultBeamWidth:6,defaultSeed:27,
        minimumBudgets:{2:TWO_MIN_BUDGET,3:THREE_MIN_BUDGET},minimumBeamWidths:{2:1,3:4},
        openingReceiverModels:{2:firstReceiverModels(2,true),3:firstReceiverModels(3,true)},
        note:`12号固定正放，滚珠从顶部洞口零初速释放。GCN 给合法放法打分，Bullet 按实际通行时间比较候选。二层从第3轮起每轮最多仿真${REDUCED_STAGE_TRIAL_LIMIT}条，三层首轮第二次落球每批最多仿真${REDUCED_STAGE_TRIAL_LIMIT}条。`};
}

async function designThree(raw,input,signal,ranker,model){
    const {modelId,checkpointSha256,trainingSamples}=publicModel(model);
    const result=await designGravityThreeLayer(input,{
        ranker,signal,presentationLimit:THREE_LIMIT,expandReceivers:true,recoverAfterSuccess:true,uprightSourceOnly:true,
        initialLandingTrialLimit:REDUCED_STAGE_TRIAL_LIMIT,
    });
    signal.throwIfAborted();
    const searchId=randomUUID();
    const environmentHash=sha(stable({physicsRevision,search:THREE_SEARCH_VERSION,completion:THREE_COMPLETION,checkpointSha256}));
    const entries=result.candidates.map(({layout,plan,scheme,flight})=>({
        candidateId:'gravity-gcn-'+layout.slice(0,24),environmentHash,
        static:{plan,scheme,flight,gravityStart:true},
        prediction:{kind:'prefix-search',searchMethod:THREE_COMPLETION,modelId,fullPose3d:true,
            functionalEntities:plan.visits.length,supportEntities:plan.entities.length-plan.visits.length,
            totalEntities:plan.entities.length,actualLayers:3,routeLayers:3},
    }));
    const diagnostics={engine:'Bullet',initialSpeed_mps:0,scoring:'gnn-plus-Bullet',starter:'12',receiverModels:firstReceiverModels(3,true),
        checkpointSha256,trainingSamples,budget:input.budget,physicsRuns:result.simulations,
        successfulCandidates:result.passes,longestSuccessfulTime_s:result.best?.time_s??null,
        recoveryUsed:result.phases.some(p=>p.phase==='recovery-second-drop'),
        secondCatchCandidates:result.secondCatch,layerCounts:{1:0,2:0,3:entries.length,4:0}};
    const response={searchId,arm:ARM,modelId,completionVersion:THREE_COMPLETION,geometryFamily:'rendered',
        environmentHash,entries,diagnostics};
    return saveRound(response,raw);
}

function saveRound(round,input){
    const directory=resolve(root,'output/platform-web/v1/designs');
    mkdirSync(directory,{recursive:true});
    writeFileSync(resolve(directory,round.searchId+'.json'),JSON.stringify({...round,input}),{flag:'wx'});
    return round;
}

async function designTwo(raw,signal,ranker,model){
    const provenance=publicModel(model);
    const round=await designGravity(raw,signal,{ranker,...provenance,expandReceivers:true,uprightSourceOnly:true,
        lateRoundTrialLimit:REDUCED_STAGE_TRIAL_LIMIT});
    return {...round,diagnostics:{...round.diagnostics,trainingSamples:provenance.trainingSamples}};
}

async function designCombined(raw,input,signal,ranker,model){
    const threeBudget=Math.max(THREE_MIN_BUDGET,Math.ceil(input.budget/2));
    const twoRaw={...raw,maxLayers:2,budget:input.budget-threeBudget};
    const threeRaw={...raw,minimumLayers:3,budget:threeBudget};
    const two=await designTwo(twoRaw,signal,ranker,model);
    const three=await designThree(threeRaw,{...input,budget:threeBudget},signal,ranker,model);
    signal.throwIfAborted();
    const environmentHash=sha(stable({completion:COMBINED_COMPLETION,layers:[two.environmentHash,three.environmentHash]}));
    const entries=[...two.entries,...three.entries];
    const twoResult=two.diagnostics,threeResult=three.diagnostics;
    const times=[twoResult.longestSuccessfulTime_s,threeResult.longestSuccessfulTime_s].filter(Number.isFinite);
    const diagnostics={engine:'Bullet',initialSpeed_mps:0,scoring:'gnn-plus-Bullet',starter:'12',receiverModels:[...new Set([...firstReceiverModels(2,true),...firstReceiverModels(3,true)])],
        ...publicModel(model),budget:input.budget,
        physicsRuns:twoResult.physicsRuns+threeResult.physicsRuns,
        successfulCandidates:twoResult.successfulCandidates+threeResult.successfulCandidates,
        longestSuccessfulTime_s:times.length?Math.max(...times):null,recoveryUsed:threeResult.recoveryUsed,
        layerCounts:{1:0,2:two.entries.length,3:three.entries.length,4:0},
        layers:{
            2:{searchId:two.searchId,...twoResult,...publicModel(model)},
            3:{searchId:three.searchId,...threeResult,...publicModel(model)},
        }};
    return saveRound({searchId:randomUUID(),arm:ARM,modelId:model.modelId,completionVersion:COMBINED_COMPLETION,
        geometryFamily:'rendered',environmentHash,entries,diagnostics},raw);
}

export function createGravityGcnSearch(model){
    let ranker=null;
    return async (raw,signal)=>{
        const layer=raw.maxLayers;
        const combined=layer===3&&raw.minimumLayers===2;
        assert(layers.includes(layer)&&(combined||raw.minimumLayers===layer),'请选择零初速两层、三层或两层＋三层');
        const input=gravityInput(layer===2?raw:{...raw,maxLayers:2,minimumLayers:2});
        if(layer===3){
            const minimum=THREE_MIN_BUDGET+(combined?TWO_MIN_BUDGET:0);
            assert(input.budget>=minimum,`当前搜索模式预算最少${minimum}次仿真`);
            assert(input.beamWidth>=4,'三层束宽最小为4');
        }
        signal.throwIfAborted();
        try{
            ranker??=await startGravityRanker(model.checkpoint);
            signal.throwIfAborted();
            if(combined)return await designCombined(raw,input,signal,ranker,model);
            return layer===2?await designTwo(raw,signal,ranker,model):await designThree(raw,input,signal,ranker,model);
        }catch(error){
            ranker?.close();
            ranker=null;
            throw error;
        }
    };
}

