// Prepare output directories before invoking the frozen benchmark runner.
// This launcher changes no search, scoring, model or physics setting.
import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,existsSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {spawn} from 'node:child_process';
const directory=resolve('output/search-rule-comparison/v1'),file=resolve(directory,'protocol.json');
const cases=existsSync(file)?JSON.parse(readFileSync(file)).cases:
    Array.from({length:12},(_,i)=>[20261110,2026112001,2026112002].map(seed=>({kit:i+1,seed}))).flat();
let prepared=0;for(const row of cases){const folder=resolve(directory,'kit-'+String(row.kit).padStart(2,'0'),'seed-'+row.seed);
    assert(folder.startsWith(directory+'\\')||folder.startsWith(directory+'/'));
    if(!existsSync(folder))prepared++;mkdirSync(folder,{recursive:true});}
writeFileSync(resolve(directory,'execution-setup.json'),JSON.stringify({directoriesChecked:cases.length,newDirectories:prepared,
    searchAndPhysicsSettingsChanged:false,launcher:'scripts/run_search_rule_comparison.mjs',checkedAt:new Date().toISOString()},null,2)+'\n');
const child=spawn(process.execPath,['scripts/compare_search_rules_12kits.mjs'],{windowsHide:true,stdio:'inherit'});
child.on('error',error=>{process.stderr.write(error.stack+'\n');process.exitCode=1;});
child.on('exit',code=>{process.exitCode=code??1;});
