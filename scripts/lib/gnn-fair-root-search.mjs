import assert from 'node:assert/strict';
import {validatePose3dInput, webForwardModes, seedPortfolio, nativeKit, candidateStock, LIMITS} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from '../../algorithms/track_gnn/scripts/lib/rendered-forward-pose3d-v3.mjs';
import {createGravityPolicy, POLICY_VERSION, POLICY} from '../../algorithms/track_gnn/scripts/lib/rendered-gravity-channel-policy-v1.mjs';
import {completeWithPlacedReceivers} from '../../algorithms/track_gnn/scripts/lib/rendered-placed-receiver-completion-v1.mjs';
import {createSearchSession} from '../../algorithms/track_gnn/scripts/lib/rendered-resumable-pose3d-search-v1.mjs';
import {legacyLayerSelection} from '../../algorithms/track_gnn/scripts/lib/rendered-pose3d-web-search-v7.mjs';
import {createFunctionalFrontier, selectFunctionalCandidates, VERSION as FRONTIER_VERSION} from '../../algorithms/track_gnn/scripts/lib/rendered-functional-count-frontier-v1.mjs';

export const VERSION = 'early-depth-diverse-fair-roots-v1';
export const BASELINE_BUDGET = 64;
export const MINIMUM_RECOMMENDED_PER_ROOT = 16;
const CANDIDATES_PER_LAYER = 6;

// Each root owns its frontier. Batching independent one-node expansions changes
// neither its scoring requests nor its ordering, and never crosses the budget.
export async function advanceFairRoots(rows, budget, progress = () => {}) {
    assert(Number.isInteger(budget) && budget >= 0);
    let expanded = 0, rounds = 0;
    const expandedByLayer = {};
    while (expanded < budget) {
        const active = rows.filter(row => row.session.hasFrontier());
        if (!active.length) break;
        const minimum = Math.min(...active.map(row => row.session.expanded()));
        const selected = active.filter(row => row.session.expanded() === minimum).slice(0, budget - expanded);
        const changes = await Promise.all(selected.map(async row => {
            const before = row.session.expanded();
            await row.session.advance(1);
            const used = row.session.expanded() - before;
            assert.equal(used, 1);
            return {layer: row.seed.layers, used};
        }));
        rounds++;
        for (const {layer, used} of changes) {
            expanded += used;
            expandedByLayer[layer] = (expandedByLayer[layer] ?? 0) + used;
        }
        progress({phase: 'fair-root-round', expanded, budget, rounds,
            activeRoots: rows.filter(row => row.session.hasFrontier()).length});
    }
    return {expanded, rounds, remaining: budget - expanded, expandedByLayer,
        activeFrontiers: rows.filter(row => row.session.hasFrontier()).length};
}

export async function searchFairRoots(raw, {score, progress = () => {}}) {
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
                frontierPolicy,
                selectModes: proposals => proposals,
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
            const budget = {...LIMITS, expansions: input.budget, beam: input.beamWidth, candidateLimit: CANDIDATES_PER_LAYER};
            const session = createSearchSession(seed.state, kit, modes, {arm: 'gnn', score, budget, dependencies});
            sessions.push({seed, session, completionPops: () => completionPops});
        }
    }
    const recommendedBudget = sessions.length * MINIMUM_RECOMMENDED_PER_ROOT;
    progress({phase: 'root-budget', requested: input.budget, rootCount: sessions.length,
        recommended: recommendedBudget, belowRecommendation: input.budget < recommendedBudget});
    // Retain the same two-stage candidate slots as v12. Only the frontier policy
    // and the allocation of actual expansion work differ from the earlier arm.
    const initial = await advanceFairRoots(sessions, Math.min(BASELINE_BUDGET, input.budget), progress);
    const baselineCandidates = new Map();
    for (const row of sessions) {
        const result = await row.session.result();
        for (const candidate of result.candidates.slice(0, LIMITS.candidatesPerSeed)) {
            if (!baselineCandidates.has(candidate.key)) baselineCandidates.set(candidate.key,
                {...candidate, layers: row.seed.layers, ...candidateStock(candidate.candidate)});
        }
    }
    const baselineByLayer = new Map();
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const candidates = [...baselineCandidates.values()].filter(candidate => candidate.layers === layer)
            .sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
        baselineByLayer.set(layer, legacyLayerSelection(candidates));
    }
    const continuation = await advanceFairRoots(sessions, input.budget - initial.expanded, progress);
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
        const selected = continuation.expanded
            ? selectFunctionalCandidates(found, CANDIDATES_PER_LAYER, baselineByLayer.get(layer))
            : baselineByLayer.get(layer);
        entries.push(...selected);
        retention.push({layers: layer, found: found.length,
            foundFunctionalCounts: [...new Set(found.map(candidate => candidate.functionalEntities))].sort((a, b) => a - b),
            baselineKeys: baselineByLayer.get(layer).map(candidate => candidate.key),
            retained: selected.map(candidate => candidate.key), retainedFunctionalCounts: selected.map(candidate => candidate.functionalEntities)});
    }
    const active = sessions.filter(row => row.session.hasFrontier());
    return {version: VERSION, entries, searches, trials, retention, diagnostics: {
        version: VERSION, frontierVersion: FRONTIER_VERSION, frontierEnabledFromFirstExpansion: true,
        fromEmptyScene: true, teacherSeedsUsed: false, trainingExamplesUsedForPlanning: false,
        budget: input.budget, baselineBudget: Math.min(BASELINE_BUDGET, input.budget), baselineExpanded: initial.expanded,
        continuation, expanded: initial.expanded + continuation.expanded, baselineCandidatesPreserved: true,
        recommendedBudget, minimumRecommendedPerRoot: MINIMUM_RECOMMENDED_PER_ROOT,
        budgetBelowRecommendation: input.budget < recommendedBudget,
        rootAllocation: sessions.map(row => ({layers: row.seed.layers, rootIndex: row.seed.index,
            expanded: row.session.expanded(), hasFrontier: row.session.hasFrontier()})),
        activeRootExpansionSpread: active.length ? Math.max(...active.map(row => row.session.expanded()))
            - Math.min(...active.map(row => row.session.expanded())) : 0,
        rootLayouts: sessions.length, rootSearches: sessions.length,
        beamMeaning: 'per distinct visited physical body count from the first expansion',
        candidateCountIncludesTerminal: true,
        layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, entries.filter(candidate => candidate.layers === layer).length])),
        retainedFunctionalCounts: Object.fromEntries(retention.map(row => [row.layers, row.retainedFunctionalCounts])),
        limits: {...LIMITS, modesPerExpansion: null, candidatesPerLayer: CANDIDATES_PER_LAYER},
        actionSelection: 'all-aligned', preScoreModeTruncation: false,
        allRoutesEnumerated: false, physicsRuns: 0, stockTotal: 16,
        placedCompletionPops: searches.reduce((sum, row) => sum + row.placedCompletionPops, 0),
        oneSolidSupportInStock: true, functionalBodiesMayBear: true,
        generatorPolicy: {version: POLICY_VERSION, settings: POLICY, checks: policy.stats},
        qualification: 'Frozen model and physics. All legal unique actions scored. Separate bounded beams by visited physical body count from the first expansion. Least-expanded active roots receive work first. Requested budget is a hard cap; the recommendation is not silently applied and does not guarantee depth, success, all16 usage or global optimality. Candidate slot rules remain the v12 two-stage rules.'
    }};
}
