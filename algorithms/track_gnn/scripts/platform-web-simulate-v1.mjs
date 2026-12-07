import {readFileSync,mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createUnifiedPlatformSimulation} from './lib/platform-simulation-v2.mjs';
import {derivePlatformLabel} from './lib/platform-dataset-labels.mjs';
import {loadWebDesign,recordView} from './lib/platform-web-v1.mjs';
import {PROJECT_ROOT as root} from './lib/platform-simulation.mjs';
let text='';for await(const chunk of process.stdin)text+=chunk;
const p=JSON.parse(text),entry=loadWebDesign(p.searchId,p.candidateId),rt=await createUnifiedPlatformSimulation();
const r=await rt.simulateCandidate(entry.static,{candidateId:entry.candidateId});
const label=derivePlatformLabel(r,{environmentHash:rt.environmentHash,profile:rt.profile,protocolHash:'web-development-only'});
const dir=resolve(root,'output/platform-web/v1/simulations');mkdirSync(dir,{recursive:true});
const file=resolve(dir,r.physicalContextHash+'.json');try{writeFileSync(file,JSON.stringify({record:r,label})+'\n',{flag:'wx'});}catch(e){if(e.code!=='EEXIST')throw e;}
console.log(JSON.stringify({candidateId:entry.candidateId,searchId:p.searchId,physical:recordView(r,label),trainingEligible:false}));
