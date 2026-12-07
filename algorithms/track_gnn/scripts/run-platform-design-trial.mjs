import { resolve } from 'node:path';
import { loadDesignTrial } from './lib/interactive-design-store.mjs';
import { createPlatformSimulation, PROJECT_ROOT } from './lib/platform-simulation.mjs';
import { loadPlatformTrial, savePlatformTrial } from './lib/platform-trial-store.mjs';
const [searchId, candidateId] = process.argv.slice(2);
if (process.argv.length !== 4) throw Error('usage: node scripts/run-platform-design-trial.mjs <searchId> <candidateId>');
const t = loadDesignTrial(PROJECT_ROOT, searchId, candidateId), runtime = await createPlatformSimulation({ root: PROJECT_ROOT });
const s = t.entry.row.static, context = runtime.contextForCandidate(s, { candidateId });
let saved = loadPlatformTrial(PROJECT_ROOT, context.physicalContextHash, runtime.environmentHash), reused = Boolean(saved);
if (!saved) saved = savePlatformTrial(PROJECT_ROOT, await runtime.simulateCandidate(s, { candidateId }));
console.log(JSON.stringify({ searchId, candidateId, physicalContextHash: context.physicalContextHash, environmentHash: runtime.environmentHash,
    file: resolve(saved.file), recordSHA256: saved.recordSHA256, reused }));
