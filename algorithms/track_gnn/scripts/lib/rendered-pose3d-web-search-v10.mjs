import {searchPose3dWeb as searchCoverage, validatePose3dInput} from './rendered-pose3d-web-search-v9.mjs';
import {candidateStock} from './rendered-pose3d-web-search-v5.mjs';
import {legacyLayerSelection} from './rendered-pose3d-web-search-v7.mjs';
import {selectFunctionalCandidates} from './rendered-functional-count-frontier-v1.mjs';

export {validatePose3dInput};
export const VERSION = 'all-aligned-modes-score-core-search-v10';
export const MAXIMUM_CANDIDATES_PER_LAYER = 6;

export function retainCoverageResult(result, raw) {
    const input = validatePose3dInput(raw), candidates = new Map();
    for (const search of result.searches) for (const candidate of search.candidates)
        if (!candidates.has(candidate.key)) candidates.set(candidate.key,
            {...candidate, layers: search.layers, ...candidateStock(candidate.candidate)});
    const entries = [], retention = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const found = [...candidates.values()].filter(candidate => candidate.layers === layer)
            .sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
        // Preserve the established score/size portfolio before adding the two
        // longer visited-body counts. This prevents all six slots clustering at
        // the largest lengths when a new search has no legacy baseline rows.
        const core = legacyLayerSelection(found);
        const selected = selectFunctionalCandidates(found, MAXIMUM_CANDIDATES_PER_LAYER, core);
        entries.push(...selected);
        retention.push({layers: layer, found: found.length, coreKeys: core.map(candidate => candidate.key),
            foundFunctionalCounts: [...new Set(found.map(candidate => candidate.functionalEntities))].sort((a, b) => a - b),
            retained: selected.map(candidate => candidate.key), retainedFunctionalCounts: selected.map(candidate => candidate.functionalEntities)});
    }
    return {...result, version: VERSION, entries, retention, diagnostics: {...result.diagnostics,
        version: VERSION, retentionVersion: 'four-score-size-core-plus-two-long-counts-v1',
        layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, entries.filter(candidate => candidate.layers === layer).length])),
        retainedFunctionalCounts: Object.fromEntries(retention.map(row => [row.layers, row.retainedFunctionalCounts]))}};
}

export async function searchPose3dWeb(raw, options) {
    return retainCoverageResult(await searchCoverage(raw, options), raw);
}
