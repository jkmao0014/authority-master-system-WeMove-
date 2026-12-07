import {validatePose3dInput, webForwardModes, seedPortfolio, nativeKit, candidateStock, LIMITS} from './rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy, POLICY_VERSION, POLICY as GRAVITY_POLICY} from './rendered-gravity-channel-policy-v1.mjs';
import {completeWithPlacedReceivers} from './rendered-placed-receiver-completion-v1.mjs';
import {createSearchSession} from './rendered-resumable-pose3d-search-v1.mjs';
import {selectFunctionalCandidates} from './rendered-functional-count-frontier-v1.mjs';
import {createDepthFrontier, advanceCoverageFrontiers, VERSION as ALLOCATION_VERSION, POLICY} from './rendered-coverage-search-policy-v1.mjs';

export {validatePose3dInput};
export const VERSION = 'all-aligned-modes-pose3d-search-v9';
export const MAXIMUM_CANDIDATES_PER_LAYER = 6;

export async function searchPose3dWeb(raw, {score, progress = () => {}}) {
    const input = validatePose3dInput(raw), modes = webForwardModes(), kit = nativeKit(raw);
    const policy = createGravityPolicy(), sessions = [], trials = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const portfolio = seedPortfolio(raw, layer, modes);
        trials.push({...portfolio, roots: portfolio.roots.map(({state, ...root}) =>
            ({...root, bodies: state.entities.length, models: state.entities.map(entity => entity.model)}))});
        progress({phase: 'initial-layouts', layers: layer, roots: portfolio.roots.length});
        for (const [index, root] of portfolio.roots.entries()) {
            const seed = {...root, index, layers: layer}, area = {cols: input.cols, rows: input.rows, maxLayers: layer};
            let completionPops = 0;
            const dependencies = {
                frontierPolicy: createDepthFrontier(input.beamWidth),
                align: (state, available) => alignedModes(state, available).filter(proposal =>
                    proposal.entity.center_mm[0] >= 24 && proposal.entity.center_mm[0] <= input.cols * 48 - 24
                    && proposal.entity.center_mm[1] <= -24 && proposal.entity.center_mm[1] >= -input.rows * 48 + 24
                    && proposal.entity.center_mm[2] <= 48 * layer - 24),
                append: (state, proposal, available, limits) => appendForwardVariants(state, proposal, available, limits)
                    .filter(child => policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed),
                finish: state => {
                    const result = completeWithPlacedReceivers(state, kit, area, policy);
                    completionPops += result.pops;
                    return result.candidate;
                }
            };
            // alignedModes emits at most one placement per catalog mode. The
            // existing model-diverse ordering therefore sees every aligned pose.
            const budget = {...LIMITS, modesPerExpansion: modes.length, expansions: input.budget,
                beam: input.beamWidth, candidateLimit: MAXIMUM_CANDIDATES_PER_LAYER};
            const session = createSearchSession(seed.state, kit, modes, {arm: 'gnn', score, budget, dependencies});
            sessions.push({seed, session, completionPops: () => completionPops});
        }
    }
    const allocation = await advanceCoverageFrontiers(sessions, input.budget, progress);
    const candidates = new Map(), searches = [];
    for (const row of sessions) {
        const result = await row.session.result();
        searches.push({layers: row.seed.layers, rootIndex: row.seed.index, rootKey: row.seed.key,
            placedCompletionPops: row.completionPops(), ...result});
        for (const candidate of result.candidates) if (!candidates.has(candidate.key)) candidates.set(candidate.key,
            {...candidate, layers: row.seed.layers, ...candidateStock(candidate.candidate)});
    }
    const entries = [], retention = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const found = [...candidates.values()].filter(candidate => candidate.layers === layer);
        const selected = selectFunctionalCandidates(found, MAXIMUM_CANDIDATES_PER_LAYER);
        entries.push(...selected);
        retention.push({layers: layer, found: found.length,
            foundFunctionalCounts: [...new Set(found.map(candidate => candidate.functionalEntities))].sort((a, b) => a - b),
            retained: selected.map(candidate => candidate.key), retainedFunctionalCounts: selected.map(candidate => candidate.functionalEntities)});
    }
    return {version: VERSION, entries, searches, trials, retention, diagnostics: {
        version: VERSION, fromEmptyScene: true, teacherSeedsUsed: false, trainingExamplesUsedForPlanning: false,
        budget: input.budget, expanded: allocation.expanded, allocationVersion: ALLOCATION_VERSION, allocation, searchPolicy: POLICY,
        rootLayouts: sessions.length, rootSearches: sessions.length, beamMeaning: 'per distinct visited physical body count',
        alignedModePruned: searches.reduce((sum, row) => sum + row.counts.modePruned, 0),
        layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, entries.filter(candidate => candidate.layers === layer).length])),
        retainedFunctionalCounts: Object.fromEntries(retention.map(row => [row.layers, row.retainedFunctionalCounts])),
        limits: {...LIMITS, modesPerExpansion: modes.length, candidatesPerLayer: MAXIMUM_CANDIDATES_PER_LAYER},
        allRoutesEnumerated: false, physicsRuns: 0, stockTotal: 16, candidateCountIncludesTerminal: true,
        placedCompletionPops: searches.reduce((sum, row) => sum + row.placedCompletionPops, 0),
        oneSolidSupportInStock: true, functionalBodiesMayBear: true,
        generatorPolicy: {version: POLICY_VERSION, settings: GRAVITY_POLICY, checks: policy.stats},
        qualification: 'All aligned catalog poses reach the original static append checks. Roots and support variants remain finite. Each root receives one warmup expansion, then layers share four-node depth bursts. Beams retain each visited-body count from the first expansion, with every fourth pop chosen by GNN score across counts. Measured successful motion time determines the selected route.'
    }};
}
