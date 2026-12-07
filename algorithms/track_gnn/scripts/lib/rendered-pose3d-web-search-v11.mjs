import {validatePose3dInput, nativeKit, candidateStock, LIMITS} from './rendered-pose3d-web-search-v5.mjs';
import {alignedModes, appendForwardVariants} from './rendered-forward-pose3d-v4.mjs';
import {createSupportedGroovePolicy, VERSION as POLICY_VERSION} from './rendered-supported-groove-policy-v1.mjs';
import {createSearchSession} from './rendered-resumable-pose3d-search-v1.mjs';
import {multiLevelModes, multiLevelRoots, createReuseFrontier, finishWithReuse,
    passageUsage, advanceReuseFrontiers, SETTINGS, VERSION as REUSE_VERSION} from './rendered-multilevel-reuse-v1.mjs';

export {validatePose3dInput};
export const VERSION = 'multilevel-bearing-reuse-pose3d-search-v11';
export const MAXIMUM_CANDIDATES_PER_LAYER = 6;

export function retainMultilevelCandidates(found, limit = MAXIMUM_CANDIDATES_PER_LAYER) {
    const byScore = [...found].sort((a, b) => b.prediction.score - a.prediction.score || a.key.localeCompare(b.key));
    const selected = [], keys = new Set();
    function add(candidate) {
        if (!candidate || keys.has(candidate.key) || selected.length >= limit) return;
        keys.add(candidate.key); selected.push(candidate);
    }
    add(byScore[0]);
    for (const predicate of [usage => usage.upperThenLowerBodies > 0, usage => usage.reusedBodies > 0,
        usage => usage.routeLayers >= 2, usage => usage.traversedBearingBodies > 0])
        add(byScore.find(candidate => predicate(candidate.reuse)));
    add([...found].sort((a, b) => b.functionalEntities - a.functionalEntities
        || b.prediction.score - a.prediction.score || a.key.localeCompare(b.key))[0]);
    for (const candidate of byScore) add(candidate);
    return selected;
}

export async function searchPose3dWeb(raw, {score, progress = () => {}}) {
    const input = validatePose3dInput(raw), modes = multiLevelModes(), kit = nativeKit(raw), policy = createSupportedGroovePolicy();
    const sessions = [], trials = [];
    const actions = {reuseVisited: 0, visitPreplaced: 0, upperThenLowerChildren: 0, legalChildren: 0};
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const portfolio = multiLevelRoots(raw, layer, modes);
        trials.push({...portfolio, roots: portfolio.roots.map(({state, ...root}) =>
            ({...root, bodies: state.entities.length, models: state.entities.map(entity => entity.model), usage: passageUsage(state)}))});
        progress({phase: 'multilevel-roots', layers: layer, roots: portfolio.roots.length});
        for (const [index, root] of portfolio.roots.entries()) {
            const seed = {...root, index, layers: layer}, area = {cols: input.cols, rows: input.rows, maxLayers: layer};
            let completionPops = 0;
            const dependencies = {
                frontierPolicy: createReuseFrontier(input.beamWidth),
                align: (state, available) => alignedModes(state, available).filter(proposal =>
                    proposal.entity.center_mm[0] >= 24 && proposal.entity.center_mm[0] <= input.cols * 48 - 24
                    && proposal.entity.center_mm[1] <= -24 && proposal.entity.center_mm[1] >= -input.rows * 48 + 24
                    && proposal.entity.center_mm[2] <= layer * 48 - 24),
                append: (state, proposal, available, limits) => {
                    const children = appendForwardVariants(state, proposal, available, limits)
                        .filter(child => policy.joint(child.state.entities, state.visits.at(-1), proposal.visit).passed
                            && policy.channel(child.state.entities, proposal.entity, proposal.visit).allowed);
                    for (const child of children) {
                        actions.legalChildren++;
                        if (child.action.kind === 'reuse-visited-entity') actions.reuseVisited++;
                        if (child.action.kind === 'visit-preplaced-entity') actions.visitPreplaced++;
                        if (passageUsage(child.state).upperThenLowerBodies) actions.upperThenLowerChildren++;
                    }
                    return children;
                },
                finish: state => {
                    const result = finishWithReuse(state, kit, area, policy);
                    completionPops += result.pops;
                    return result.candidate;
                }
            };
            const budget = {...LIMITS, modesPerExpansion: modes.length, bearingVariants: SETTINGS.bearingVariants,
                supportPops: SETTINGS.supportPops, expansions: input.budget, beam: input.beamWidth};
            const session = createSearchSession(seed.state, kit, modes, {arm: 'gnn', score, budget, dependencies});
            sessions.push({seed, session, completionPops: () => completionPops});
        }
    }
    const allocation = await advanceReuseFrontiers(sessions, input.budget, progress), searches = [], candidates = new Map();
    for (const row of sessions) {
        const result = await row.session.result();
        searches.push({layers: row.seed.layers, rootIndex: row.seed.index, rootKey: row.seed.key,
            placedCompletionPops: row.completionPops(), ...result});
        for (const candidate of result.candidates) if (!candidates.has(candidate.key)) candidates.set(candidate.key,
            {...candidate, layers: row.seed.layers, ...candidateStock(candidate.candidate), reuse: passageUsage(candidate.candidate.plan)});
    }
    const entries = [], retention = [];
    for (let layer = input.minimumLayers; layer <= input.maxLayers; layer++) {
        const found = [...candidates.values()].filter(candidate => candidate.layers === layer);
        const selected = retainMultilevelCandidates(found);
        entries.push(...selected);
        retention.push({layers: layer, found: found.length,
            foundUpperThenLower: found.filter(candidate => candidate.reuse.upperThenLowerBodies).length,
            foundReused: found.filter(candidate => candidate.reuse.reusedBodies).length,
            retained: selected.map(candidate => candidate.key),
            retainedFunctionalCounts: selected.map(candidate => candidate.functionalEntities)});
    }
    return {version: VERSION, entries, searches, trials, retention, diagnostics: {
        version: VERSION, reuseVersion: REUSE_VERSION, settings: SETTINGS, allocation, actions,
        expanded: allocation.expanded, budget: input.budget, alignedModePruned: searches.reduce((sum, row) => sum + row.counts.modePruned, 0),
        fromEmptyScene: true, teacherSeedsUsed: false, trainingExamplesUsedForPlanning: false,
        rootLayouts: sessions.length, rootSearches: sessions.length, beamMeaning: 'per visited-body count, route layers and channel-reuse phase',
        stockTotal: 16, physicsRuns: 0, allRoutesEnumerated: false, candidateCountIncludesTerminal: true,
        functionalBodiesMayBear: true, reusedEntitiesConsumeStockOnce: true,
        modesAvailableForForwardExpansion: modes.length, generatorPolicy: POLICY_VERSION, supportedGrooves: policy.contextStats,
        placedCompletionPops: searches.reduce((sum, row) => sum + row.placedCompletionPops, 0),
        layerCounts: Object.fromEntries([1, 2, 3, 4].map(layer => [layer, entries.filter(candidate => candidate.actualLayers === layer).length])),
        qualification: 'Original registered channels including certified straight splits are searched from empty scenes. Functional bearing variants and distinct-height reuse branches have separate finite quotas. Body pose and stock stay fixed on reuse, all joins retain the original static checks, and physics validation remains required.'
    }};
}
