import {validatePose3dInput, webForwardModes, seedPortfolio, nativeKit, candidateStock, LIMITS} from './rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from './rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy, POLICY_VERSION, POLICY} from './rendered-gravity-channel-policy-v1.mjs';
import {completeWithPlacedReceivers} from './rendered-placed-receiver-completion-v1.mjs';
import {createSearchSession} from './rendered-resumable-pose3d-search-v1.mjs';
import {legacyLayerSelection} from './rendered-pose3d-web-search-v7.mjs';
import {createFunctionalFrontier, selectFunctionalCandidates, continueLayerFrontiers, VERSION as FRONTIER_VERSION} from './rendered-functional-count-frontier-v1.mjs';

export {validatePose3dInput};
export const VERSION = 'functional-count-diverse-pose3d-search-v8';
export const MAXIMUM_CANDIDATES_PER_LAYER = 6;
export const BASELINE_BUDGET = 64;

export async function searchPose3dWeb(raw, {score, progress = () => {}, actionSelection = 'portfolio', version = VERSION}) {
    if (!['portfolio', 'all-aligned'].includes(actionSelection)) throw Error('Unknown action selection');
    const allActions = actionSelection === 'all-aligned';
    const input = validatePose3dInput(raw), modes = webForwardModes(), kit = nativeKit(raw);
    const policy = createGravityPolicy(), sessions = [], trials = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const portfolio = seedPortfolio(raw, layer, modes);
        trials.push({...portfolio, roots: portfolio.roots.map(({state, ...root}) =>
            ({...root, bodies: state.entities.length, models: state.entities.map(entity => entity.model)}))});
        progress({phase: 'initial-layouts', layers: layer, roots: portfolio.roots.length});
        for (const [index, root] of portfolio.roots.entries()) {
            const seed = {...root, index, layers: layer}, frontierPolicy = createFunctionalFrontier(input.beamWidth);
            const area = {cols: input.cols, rows: input.rows, maxLayers: layer};
            let completionPops = 0;
            const dependencies = {
                selectModes: allActions ? proposals => proposals : undefined,
                align: (state, available) => alignedModes(state, available).filter(proposal =>
                    proposal.entity.center_mm[0] >= 24 && proposal.entity.center_mm[0] <= input.cols * 48 - 24
                    && proposal.entity.center_mm[1] <= -24 && proposal.entity.center_mm[1] >= -input.rows * 48 + 24
                    && proposal.entity.center_mm[2] <= 48 * layer - 24),
                append: (state, proposal, available, limits) => appendForwardVariants(state, proposal, available, limits)
                    .filter(child => policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed),
                finish: (state, currentKit) => {
                    const result = completeWithPlacedReceivers(state, currentKit, area, policy);
                    completionPops += result.pops;
                    return result.candidate;
                }
            };
            const budget = {...LIMITS, expansions: input.budget, beam: input.beamWidth, candidateLimit: MAXIMUM_CANDIDATES_PER_LAYER};
            const session = createSearchSession(seed.state, kit, modes, {arm: 'gnn', score, budget, dependencies});
            sessions.push({seed, session, frontierPolicy, completionPops: () => completionPops});
        }
    }
    // Reproduce the original bounded portfolio before extending its surviving roots.
    // Unused baseline quota also funds continuation when the total budget is 64.
    let remainingBaseline = Math.min(BASELINE_BUDGET, input.budget);
    const baselineCandidates = new Map();
    for (const [index, row] of sessions.entries()) {
        const quota = Math.floor(remainingBaseline / (sessions.length - index));
        await row.session.advance(quota);
        remainingBaseline -= row.session.expanded();
        const result = await row.session.result();
        for (const candidate of result.candidates.slice(0, LIMITS.candidatesPerSeed)) {
            if (!baselineCandidates.has(candidate.key)) baselineCandidates.set(candidate.key,
                {...candidate, layers: row.seed.layers, ...candidateStock(candidate.candidate)});
        }
        progress({phase: 'baseline-root', layers: row.seed.layers, root: row.seed.index, expanded: row.session.expanded()});
    }
    const baselineByLayer = new Map();
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const candidates = [...baselineCandidates.values()].filter(candidate => candidate.layers === layer)
            .sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
        baselineByLayer.set(layer, legacyLayerSelection(candidates));
    }
    for (const row of sessions) row.session.setFrontierPolicy(row.frontierPolicy);
    const baselineExpanded = sessions.reduce((sum, row) => sum + row.session.expanded(), 0);
    const continuation = await continueLayerFrontiers(sessions, input.budget - baselineExpanded);
    progress({phase: 'length-continuation-done', ...continuation});
    const candidates = await collectCandidates(sessions), searches = [];
    for (const row of sessions) {
        const result = await row.session.result();
        searches.push({layers: row.seed.layers, rootIndex: row.seed.index, rootKey: row.seed.key,
            placedCompletionPops: row.completionPops(), ...result});
    }
    const entries = [], retention = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const found = [...candidates.values()].filter(candidate => candidate.layers === layer);
        const selected = continuation.expanded
            ? selectFunctionalCandidates(found, MAXIMUM_CANDIDATES_PER_LAYER, baselineByLayer.get(layer))
            : baselineByLayer.get(layer);
        entries.push(...selected);
        retention.push({layers: layer, found: found.length,
            foundFunctionalCounts: [...new Set(found.map(candidate => candidate.functionalEntities))].sort((a, b) => a - b),
            baselineKeys: baselineByLayer.get(layer).map(candidate => candidate.key),
            retained: selected.map(candidate => candidate.key), retainedFunctionalCounts: selected.map(candidate => candidate.functionalEntities)});
    }
    return {version, entries, searches, trials, retention, diagnostics: {
        version, frontierVersion: FRONTIER_VERSION, fromEmptyScene: true,
        teacherSeedsUsed: false, trainingExamplesUsedForPlanning: false,
        budget: input.budget, baselineBudget: Math.min(BASELINE_BUDGET, input.budget), baselineExpanded, continuation,
        expanded: baselineExpanded + continuation.expanded, baselineCandidatesPreserved: true,
        rootLayouts: sessions.length, rootSearches: sessions.length,
        beamMeaning: 'per distinct visited physical body count', candidateCountIncludesTerminal: true,
        layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, entries.filter(candidate => candidate.layers === layer).length])),
        retainedFunctionalCounts: Object.fromEntries(retention.map(row => [row.layers, row.retainedFunctionalCounts])),
        limits: {...LIMITS, modesPerExpansion: allActions ? null : LIMITS.modesPerExpansion, candidatesPerLayer: MAXIMUM_CANDIDATES_PER_LAYER},
        actionSelection, preScoreModeTruncation: !allActions,
        allRoutesEnumerated: false, physicsRuns: 0, stockTotal: 16,
        placedCompletionPops: searches.reduce((sum, row) => sum + row.placedCompletionPops, 0),
        oneSolidSupportInStock: true, functionalBodiesMayBear: true,
        generatorPolicy: {version: POLICY_VERSION, settings: POLICY, checks: policy.stats},
        qualification: 'Finite node budget. Beams retain distinct visited-body counts separately, and their next expansions cycle across counts. Each layer receives a share of continuation work. Complete candidate retention covers visited-body counts, with GNN-best retained. Supports consume inventory, reused bodies count once, and all candidates require physics verification. Actual completed motion time determines the best measured candidate.'
    }};
}

async function collectCandidates(sessions) {
    const candidates = new Map();
    for (const row of sessions) {
        const result = await row.session.result();
        for (const candidate of result.candidates) {
            if (!candidates.has(candidate.key)) candidates.set(candidate.key,
                {...candidate, layers: row.seed.layers, ...candidateStock(candidate.candidate)});
        }
    }
    return candidates;
}
