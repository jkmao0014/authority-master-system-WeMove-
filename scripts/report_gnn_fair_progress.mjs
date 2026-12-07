import {readFileSync, existsSync} from 'node:fs';
const directory = 'output/gnn-fair-root-search/v1';
const names = JSON.parse(readFileSync(directory + '/protocol.json')).cases;
const rows = names.map(name => {
    const base = directory + '/' + name;
    if (existsSync(base + '/result.json')) {
        const result = JSON.parse(readFileSync(base + '/result.json'));
        return {case: name, phase: 'physically-checked', bestTime_s: result.bestTime_s,
            successfulFunctional: result.maximumSuccessfulFunctional};
    }
    if (existsSync(base + '/design.json')) {
        const design = JSON.parse(readFileSync(base + '/design.json'));
        return {case: name, phase: 'design-saved', candidates: design.entries.length,
            maximumFunctional: Math.max(0, ...design.entries.map(entry => entry.prediction.functionalEntities))};
    }
    if (!existsSync(base + '/progress.log')) return {case: name, phase: 'waiting'};
    const lines = readFileSync(base + '/progress.log', 'utf8').trim().split(/\r?\n/);
    const last = [...lines].reverse().find(line => line.startsWith('{'));
    const event = last ? JSON.parse(last) : {};
    return {case: name, phase: 'generating', expanded: event.phase === 'fair-root-round'
        ? event.expanded + (event.budget === 192 ? 64 : 0) : null, event};
});
console.log(JSON.stringify({mainInventoriesGenerated: rows.filter(row => row.case.startsWith('fair-256-')
    && ['design-saved', 'physically-checked'].includes(row.phase)).length,
    mainInventoriesChecked: rows.filter(row => row.case.startsWith('fair-256-') && row.phase === 'physically-checked').length,
    active: rows.filter(row => row.phase === 'generating'),
    checked: rows.filter(row => row.phase === 'physically-checked')}, null, 2));
