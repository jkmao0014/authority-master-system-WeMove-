// Follow one known branch without interpreting unvisited alternatives as failures.
export function traceReferenceBranch(searches, prefixKeys, candidateKey, retainedKeys) {
    const rows = [];
    // Terminal closure runs when a child is generated, before it is retained or expanded.
    const completed = searches.some(search => search.candidates.some(candidate => candidate.key === candidateKey));
    if (completed) return {rows: searches.flatMap(search => search.events.filter(event => prefixKeys.includes(event.stateKey))
        .map(event => ({prefixVisits: prefixKeys.indexOf(event.stateKey) + 1, expansion: event.expansion,
            visits: event.visits, rootIndex: search.rootIndex, layers: search.layers}))),
        firstDivergence: {stage: retainedKeys.includes(candidateKey) ? 'reference-retained' : 'complete-but-not-retained',
            prefixVisits: prefixKeys.length}};
    for (const search of searches) {
        const rootEvent = search.events[0];
        if (rootEvent?.stateKey !== prefixKeys[0]) continue;
        for (let index = 0; index < prefixKeys.length; index++) {
            const event = search.events.find(row => row.stateKey === prefixKeys[index]);
            if (!event) {
                const creator = search.events.find(row => row.children.some(child => child.key === prefixKeys[index]));
                const removal = creator && search.events.find(row => row.expansion >= creator.expansion
                    && !row.keptKeys.includes(prefixKeys[index])
                    && row.stateKey !== prefixKeys[index]);
                return {rows, firstDivergence: {stage: removal ? 'beam-pruned' : 'not-expanded-within-budget',
                    prefixVisits: index + 1, expansion: removal?.expansion ?? null}};
            }
            rows.push({prefixVisits: index + 1, expansion: event.expansion, visits: event.visits,
                rootIndex: search.rootIndex, layers: search.layers});
            if (index === prefixKeys.length - 1) break;
            const child = event.children.find(row => row.key === prefixKeys[index + 1]);
            if (!child) return {rows, firstDivergence: {stage: 'reference-child-not-generated',
                prefixVisits: index + 1, expansion: event.expansion}};
            if (!event.keptKeys.includes(child.key)) return {rows, firstDivergence: {stage: 'beam-pruned',
                prefixVisits: index + 2, expansion: event.expansion}};
        }
        break;
    }
    return {rows, firstDivergence: {stage: rows.length ? 'terminal-not-archived' : 'root-not-expanded',
        prefixVisits: rows.length}};
}
