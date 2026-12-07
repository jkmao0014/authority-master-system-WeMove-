import assert from 'node:assert/strict';
import {existsSync,readFileSync} from 'node:fs';
import {resolve,sep} from 'node:path';
import {PROJECT_ROOT as root,sha} from './platform-simulation.mjs';
import {stepwiseDeployment} from './platform-web-stepwise-v3.mjs';
import {scorerProcess} from './rendered-score-process-v1.mjs';
import {kitScorerProcess} from './rendered-kit-score-v1.mjs';
const pointer=resolve(root,'assets/data/rendered-kit16/v1/deployment.json'),read=p=>JSON.parse(readFileSync(p));
export function renderedKitDeployment(){
    if(!existsSync(pointer))return{...stepwiseDeployment(),directory:null,transferOnly:true,unknownModelTypes:['12.glb']};
    const p=read(pointer),folder=resolve(root,p.directory);assert(folder.startsWith(resolve(root,'ml/experiments/rendered-kit16/v1')+sep));
    const manifestFile=resolve(folder,'review-manifest.json');assert.equal(sha(readFileSync(manifestFile)),p.manifestSHA256);
    const manifest=read(manifestFile),protocol=read(resolve(folder,'protocol.json')),audit=read(resolve(folder,'audit.json'));
    assert(manifest.passed&&audit.passed&&!protocol.spec.smoke);assert.equal(protocol.spec.stockTotal,16);assert.equal(protocol.spec.supportStock,1);assert.equal(protocol.spec.flightEnabled,false);
    for(const file of ['protocol.json','audit.json','vocabulary.json','report.json',...protocol.spec.seeds.map(seed=>seed+'/model.pt')])assert.equal(sha(readFileSync(resolve(folder,file))),manifest.files[file]);
    for(const [f,h]of Object.entries(p.runtimeSourcePins))assert.equal(sha(readFileSync(resolve(root,f))),h,'Kit scorer source changed '+f);
    const report=read(resolve(folder,'report.json'));assert(report.counts.fit.twelveActions>0);
    const physicalAuditFile=resolve(root,p.physicalAuditFile);assert.equal(sha(readFileSync(physicalAuditFile)),p.physicalAuditSHA256);
    const physicalAudit=read(physicalAuditFile);assert(physicalAudit.passed);assert.equal(physicalAudit.datasetSHA256,protocol.datasetSHA256);
    return{modelId:'rendered-kit16-gnn-v1',displayName:'16块套装逐步GNN v1（含12号）',directory:p.directory,environmentHash:protocol.environmentHash,
        checkpoints:protocol.spec.seeds.map(seed=>({seed,SHA256:manifest.files[seed+'/model.pt']})),
        weightsRetrained:true,transferOnly:false,unknownModelTypes:[],stockTotal:16,supportStock:1,flightEnabled:false,
        scoreMeaning:'relative sibling score trained on observed bounded-continuation rewards; no calibrated success probability or global optimal value',
        trainingCounts:report.counts,developmentOnly:true};
}
export function renderedKitScorer(signal){const model=renderedKitDeployment();return model.directory?kitScorerProcess(signal,model.directory):scorerProcess(signal);}
