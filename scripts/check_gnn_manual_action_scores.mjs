import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {offlineScorer} from './lib/gnn-offline-scorer.mjs';
import {webForwardModes} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from '../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy} from '../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {decisionInput, stateKey} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-search-v2.mjs';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {MODEL_DIRECTORY} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-model-v8.mjs';

const folder = resolve('output/gnn-all-actions/v1');
const read = file => JSON.parse(readFileSync(file));
const audit = read('output/gnn-user-route-audit/v1/generator-audit.json');
const plan = read('output/gnn-user-route-audit/v1/declared-plan.json');
const entities = plan.entities.map(e => ({...e, center_mm: e.center_mm.map((x, k) => x + audit.shift_mm[k])}));
const inventory = Object.fromEntries(Object.entries(audit.input.inventory).map(([name, count]) => [name.slice(0, -4), count]));
const modes = webForwardModes(), policy = createGravityPolicy();
installExactQueryCache();
const scorer = await offlineScorer(resolve('algorithms/track_gnn', MODEL_DIRECTORY));
const rows = [], same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
try {
    for (let index = 1; index < entities.length - 1; index++) {
        const state = {inventory, entities: entities.slice(0, index), visits: plan.visits.slice(0, index)};
        const desired = entities[index], visit = plan.visits[index];
        const aligned = alignedModes(state, modes), legal = [], seen = new Set();
        for (const proposal of aligned) {
            for (const child of appendForwardVariants(state, proposal, modes, {maximumVariants: 3, maximumSupportPops: 48})) {
                if (!policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed) continue;
                const key = stateKey(child.state);
                if (seen.has(key)) continue;
                seen.add(key); legal.push({...child, key, proposal});
            }
        }
        const scores = await scorer.score(legal.map(child => ({kind: 'action', input: decisionInput(state, child.action)})));
        const ordered = legal.map((child, n) => ({child, score: scores[n]}))
            .sort((a, b) => b.score.score - a.score.score || a.child.key.localeCompare(b.child.key));
        const target = ordered.findIndex(row => row.child.proposal.entity.model === desired.model
            && same(row.child.proposal.entity.center_mm, desired.center_mm) && same(row.child.proposal.entity.r, desired.r)
            && row.child.proposal.visit.input === visit.input && row.child.proposal.visit.output === visit.output);
        assert(target >= 0, 'Manual action must survive all geometry checks and receive a score');
        const row = {step: index, nextModel: desired.model, aligned: aligned.length, legalScored: ordered.length,
            targetRank: target + 1, targetScore: ordered[target].score, bestScore: ordered[0].score,
            topFourModels: ordered.slice(0, 4).map(row => row.child.proposal.entity.model)};
        rows.push(row);
        writeFileSync(resolve(folder, 'manual-action-scores.json'), JSON.stringify({completed: false, rows}, null, 2));
        console.log(JSON.stringify(row));
    }
    const routeScore = await scorer.score([{kind: 'route', input: staticRoute({plan: {...plan, entities}}, inventory)}]);
    writeFileSync(resolve(folder, 'manual-action-scores.json'), JSON.stringify({completed: true, rows, routeScore,
        qualification: 'Manual prefixes supplied for diagnosis. Rank is among legal siblings at that prefix. This does not reproduce the complete frontier competition or prove an autonomous search success.',
        trainingEligible: false}, null, 2));
} finally {scorer.close();}
