import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {staticRoute} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-curriculum-v1.mjs';
import {webForwardModes, seedPortfolio} from '../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {completionModes} from '../algorithms/track_gnn/scripts/lib/rendered-placed-receiver-completion-v1.mjs';
import {installExactQueryCache} from '../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {sha, stable} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const lines = file => readFileSync(file, 'utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const directory = resolve('output/gnn-multilevel-reuse/v1');
mkdirSync(directory, {recursive: true});
installExactQueryCache();
function usage(graph) {
    const byId = new Map(graph.entities.map(entity => [entity.id, entity]));
    const used = new Map();
    for (const [index, visit] of graph.visits.entries()) {
        if (!used.has(visit.entityId)) used.set(visit.entityId, []);
        const heights = [visit.input.position_mm[2], visit.output?.position_mm[2] ?? visit.input.position_mm[2]];
        used.get(visit.entityId).push({index, ports: [visit.input.portId, visit.output?.portId ?? null],
            meanHeight: (heights[0] + heights[1]) / 2});
    }
    const repeated = [...used].filter(([, visits]) => visits.length > 1);
    const upperThenLower = repeated.filter(([, visits]) => visits.some((visit, index) =>
        visits.slice(index + 1).some(later => later.meanHeight < visit.meanHeight - .00002)));
    const bearing = graph.entities.filter(lower => graph.entities.some(upper =>
        Math.abs(upper.center_mm[0] - lower.center_mm[0]) < .00002
        && Math.abs(upper.center_mm[1] - lower.center_mm[1]) < .00002
        && Math.abs(upper.center_mm[2] - lower.center_mm[2] - 48) < .00002));
    return {total: graph.entities.length, functional: used.size, supports: graph.entities.length - used.size,
        routeLayers: new Set([...used.keys()].map(id => byId.get(id).center_mm[2])).size,
        reused: repeated.length, upperThenLower: upperThenLower.length,
        bearingOtherThan1: bearing.filter(entity => entity.model !== '1').length,
        bearingAndTraversed: bearing.filter(entity => used.has(entity.id)).length,
        reusedModels: repeated.map(([id, visits]) => ({id, model: byId.get(id).model, visits}))};
}
function summary(rows) {
    const result = {structures: rows.length, reused: 0, upperThenLower: 0, bearingOtherThan1: 0,
        bearingAndTraversed: 0, byRouteLayers: {}, maximumFunctional: 0};
    for (const row of rows) {
        for (const key of ['reused', 'upperThenLower', 'bearingOtherThan1', 'bearingAndTraversed'])
            if (row[key]) result[key]++;
        result.byRouteLayers[row.routeLayers] = (result.byRouteLayers[row.routeLayers] ?? 0) + 1;
        result.maximumFunctional = Math.max(result.maximumFunctional, row.functional);
    }
    return result;
}
const contexts = lines('output/gnn-long-training/v1/data/qualified-contexts.jsonl');
const newer = [...new Map(contexts.map(row => [row.physical, row])).values()]
    .map(row => ({id: row.physical, target: row.target, ...usage(row.input)}));
const old = [...new Map(lines('output/gnn-long-training/v1/data/legacy/routes.inputs.jsonl')
    .map(row => [sha(stable({entities: row.input.entities, visits: row.input.visits})), row])).values()]
    .map(row => ({id: row.layoutId, ...usage(row.input)}));
const oldActions = lines('output/gnn-long-training/v1/data/legacy/decisions.inputs.jsonl');
const cases = read('output/gnn-cache/v1/api-cases.json'), kits = [];
for (const test of cases) {
    const prefix = 'kit-' + String(test.number).padStart(2, '0'), {arm, ...input} = test.input;
    const raw = JSON.parse(gunzipSync(readFileSync(resolve('output/gnn-coverage-search/v1', prefix, 'search-evidence.json.gz'))));
    const kept = read(resolve('output/gnn-coverage-search/v2', prefix, 'design.json'));
    const inventory = Object.fromEntries(Object.entries(input.inventory).map(([name, count]) => [name.replace('.glb', ''), count]));
    const candidates = new Map();
    for (const search of raw.searches) for (const candidate of search.candidates)
        if (!candidates.has(candidate.key)) candidates.set(candidate.key, usage(staticRoute(candidate.candidate, inventory)));
    kits.push({number: test.number, archived: summary([...candidates.values()]),
        retained: summary(kept.entries.map(entry => usage(staticRoute({plan: entry.static.plan}, inventory)))),
        roots: [2, 3].map(layer => {
            const portfolio = seedPortfolio(input, layer);
            return {layer, roots: portfolio.roots.map(root => ({modeId: root.modeId,
                ...usage(staticRoute({plan: root.state}, inventory)), method: root.evidence.method}))};
        })});
}
const originalModes = webForwardModes(), closureModes = completionModes();
const report = {completed: true, developmentOnly: true,
    training: {legacy: summary(old), additions: summary(newer),
        legacyActionGraphs: oldActions.length, legacyReuseActions: oldActions.filter(row => row.input.action.kind === 'reuse-visited-entity').length,
        additionSuccessfulReuse: newer.filter(row => row.target === 1 && row.reused).length},
    onlineModes: {original: originalModes.length, closure: closureModes.length,
        closureOnly: closureModes.filter(mode => !originalModes.some(original => original.id === mode.id)).length},
    kits, observations: [
        'Functional bearing poses and repeated entity visits already exist in the append implementation.',
        'The normal root portfolio keeps one bearing variant per first mode and prefers a direct vertical-to-MK column.',
        'Main beams group by unique visited body count, so channel reuse does not increase their depth priority.',
        'Closure-only split channels are absent from normal forward expansion.'
    ]};
writeFileSync(resolve(directory, 'baseline-audit.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({training: report.training, modes: report.onlineModes,
    kits: kits.map(row => ({kit: row.number, archivedReuse: row.archived.reused,
        retainedReuse: row.retained.reused, archivedUpperThenLower: row.archived.upperThenLower}))}));
