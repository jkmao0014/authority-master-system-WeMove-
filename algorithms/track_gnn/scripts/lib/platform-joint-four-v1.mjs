import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { THREE_ARM, THREE_CANDIDATE_LIMIT } from './platform-combined-layers-v1.mjs';
import { twoLayerEnvironment, twoLayerInput, CANDIDATE_LIMIT as TWO_LIMIT, searchKit } from './platform-two-layer-v2.mjs';
import { boundaryScorer } from './rendered-pose3d-boundary-scorer-v1.mjs';
import { curriculum, staticRoute } from './rendered-pose3d-curriculum-v1.mjs';
import { searchFourDrops, FOUR_DROP_METHOD, FOUR_LIMIT } from './rendered-four-layer-drops-v1.mjs';
import { PROJECT_ROOT as root, sha, stable } from './platform-simulation.mjs';

export const JOINT_ARM = 'stepwise-one-four-joint';
export const JOINT_MODEL = 'rendered-kit16-one-four-joint-v1';
export const JOINT_COMPLETION = 'native-ordered-one-two-three-four-default-v1';
export const JOINT_MAXIMUM_CANDIDATES = 6 + TWO_LIMIT + THREE_CANDIDATE_LIMIT + FOUR_LIMIT;
const MODEL_DIRECTORY = 'ml/experiments/platform-joint-four/v1';
const DISPLAY = '1～4层综合 · 新版 GNN';

export function jointEnvironment() {
    const source = twoLayerEnvironment().environment;
    const environment = {...source,version:JOINT_COMPLETION,observerVersion:JOINT_COMPLETION};
    return {environment,environmentHash:sha(stable(environment))};
}

export function jointFourModel() {
    const bytes = readFileSync(resolve(root,MODEL_DIRECTORY,'manifest.json'));
    const manifest = JSON.parse(bytes);
    assert.equal(manifest.trainingVersion,'joint-layers-1-4-v1');
    return {
        online:true,modelId:JOINT_MODEL,modelDisplayName:DISPLAY,fullPose3d:true,
        checkpointModelId:manifest.trainingVersion,modelManifestSHA256:sha(bytes),members:manifest.members.length,
        availableLayerSearch:[1,2,3,4],defaultMaxLayers:4,defaultBudget:640,defaultStartModel:'auto',
        defaultSeed:20261121,minimumBudget:128,maximumCandidates:JOINT_MAXIMUM_CANDIDATES,
        profile:{ball:jointEnvironment().environment.ball},
        note:'保留现有一至三层搜索，新增四层生成与新版 GNN 动作评分。所有候选按同一仿真设置比较用时。',
    };
}

export function jointInputs(raw) {
    const {arm,...input} = raw;
    assert(arm===JOINT_ARM&&input.minimumLayers===1&&input.maxLayers===4,'请选择1～4层综合');
    const checked = twoLayerInput({...input,maxLayers:2,minimumLayers:2});
    assert(checked.budget>=128,'1～4层综合至少需要128次总主展开');
    const budgetFour = Math.max(32,Math.floor(checked.budget/5));
    return {checked,budgetFour,baseline:{...input,arm:THREE_ARM,maxLayers:3,minimumLayers:1,budget:checked.budget-budgetFour}};
}

async function annotateLower(entries, inventory, score) {
    const requests = [], annotated = [];
    for (const entry of entries) {
        const plan = entry.static.plan;
        if (!plan?.visits?.length) continue;
        try {
            const steps = curriculum(staticRoute({plan},inventory)).steps;
            const step = steps.find(row=>row.index===plan.visits.length-2);
            if (!step) continue;
            requests.push({kind:'action',input:{state:step.state,action:step.action}});
            annotated.push(entry);
        } catch (error) {
            if (!String(error.message).includes('all counted bodies must be placed')) throw error;
        }
    }
    // Lower-layer candidates keep their existing ordering and verified results.
    // Try each layer separately, because older rules can contain ports outside the joint model's gap contract.
    const pairs = requests.map((request,i)=>({request,entry:annotated[i]}));
    const byLayer = Map.groupBy(pairs,row=>row.entry.prediction.actualLayers);
    let count = 0;
    for (const samples of byLayer.values()) {
        let results;
        try { results = await score(samples.map(row=>row.request)); }
        catch (error) {
            if (!/unsupported planned gap|disconnected ordered ports|missing counted bearing/.test(error.message)) throw error;
            continue;
        }
        for (const [i, result] of results.entries()) {
            samples[i].entry.prediction.jointActionScore = result.score;
            count++;
        }
    }
    return count;
}

export async function designJointFour(body,designLower,signal) {
    const {checked,baseline,budgetFour} = jointInputs(body);
    const {environment,environmentHash} = jointEnvironment();
    const started = performance.now();
    const lower = await designLower(baseline);
    signal.throwIfAborted();
    const scorer = await boundaryScorer({modelDirectory:MODEL_DIRECTORY,entryScript:'ml/serve_rendered_joint_four_v1.py'});
    const onAbort = ()=>scorer.close();
    signal.addEventListener('abort',onAbort,{once:true});
    try {
        signal.throwIfAborted();
        const preserved = lower.entries.map(entry=>({...entry,environmentHash,prediction:{...entry.prediction}}));
        const four = await searchFourDrops(preserved,checked,items=>scorer.score(items),signal,{
            cap:Math.min(192,budgetFour*2),probeLimit:Math.max(12,Math.min(24,Math.floor(budgetFour/4))),
            kit:searchKit(checked.nativeInventory),
        });
        const lowerScored = await annotateLower(preserved,checked.nativeInventory,items=>scorer.score(items));
        signal.throwIfAborted();
        const additional = four.entries.map(({candidateId,static:geometry,prediction,value})=>({
            candidateId,static:geometry,environmentHash,prediction:{
                ...prediction,kind:'prefix-search',modelId:JOINT_MODEL,fullPose3d:true,
                searchMethod:FOUR_DROP_METHOD,jointActionScore:value,notCalibratedProbability:true,
            },
        }));
        const entries = [...preserved,...additional];
        assert(entries.length<=JOINT_MAXIMUM_CANDIDATES);
        assert(new Set(entries.map(row=>row.candidateId)).size===entries.length);
        const searchId = randomUUID();
        const diagnostics = {
            modelDisplayName:DISPLAY,environment,baselineSearchId:lower.searchId,
            layerCounts:{...lower.diagnostics.layerCounts,4:additional.length},budgetFour,
            jointLowerActionsScored:lowerScored,layers:lower.diagnostics.layers,
            fourLayer:four.diagnostics, elapsed_s:(performance.now()-started)/1000,
        };
        const {arm,...input} = body;
        const evidenceDirectory = 'output/platform-web/v21/designs/'+searchId;
        const evidence = gzipSync(JSON.stringify({input,diagnostics}));
        const record = JSON.parse(JSON.stringify({searchId,arm,geometryFamily:'rendered',modelId:JOINT_MODEL,
            completionVersion:JOINT_COMPLETION,environmentHash,entries,diagnostics}));
        mkdirSync(resolve(root,evidenceDirectory),{recursive:true});
        writeFileSync(resolve(root,evidenceDirectory,'search-evidence.json.gz'),evidence,{flag:'wx'});
        const rounds = resolve(root,'output/platform-web/v1/designs');
        mkdirSync(rounds,{recursive:true});
        writeFileSync(resolve(rounds,searchId+'.json'),
            JSON.stringify({...record,input,evidenceDirectory,traceSHA256:sha(evidence)}),{flag:'wx'});
        return record;
    } finally {
        signal.removeEventListener('abort',onAbort);
        scorer.close();
    }
}

