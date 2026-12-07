// Reserve independent opportunities for different physical inventory counts.
export function retainByBlockCount(ranked, limit, countOf, {baseline = [], preferred = []} = {}) {
    const chosen = [], chosenSet = new Set();
    const groups = new Map();
    for (const row of ranked) {
        const count = countOf(row);
        if (!groups.has(count)) groups.set(count, []);
        groups.get(count).push(row);
    }
    const counts = [...new Set([...preferred, ...[...groups.keys()].sort((a,b)=>b-a)])];
    function take(row) {
        if (!row || chosen.length >= limit || chosenSet.has(row)) return;
        chosen.push(row);
        chosenSet.add(row);
    }
    for (const row of baseline) take(row);
    const covered = new Set(chosen.map(countOf));
    for (const count of counts) if (!covered.has(count)) take(groups.get(count)?.[0]);
    for (let i=0;chosen.length<limit&&counts.some(count=>groups.get(count)?.[i]);i++)
        for (const count of counts) take(groups.get(count)?.[i]);
    return chosen;
}

export function countsByPhysicalSize(rows,countOf) {
    const counts={};
    for(const row of rows) {
        const count=countOf(row);
        counts[count]=(counts[count]??0)+1;
    }
    return counts;
}
