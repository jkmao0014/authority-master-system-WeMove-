export const COMPLETION_WEB_VERSION = '6.3.8-F6-F-completion-web-v1';
export function validateCompletionWebConfig(raw) {
    const integer = (value, min, max, name) => {
        if (!Number.isInteger(value) || value < min || value > max) throw new Error(`${name}必须为${min}～${max}整数`);
        return value;
    };
    const allowed = ['2.glb', '5.glb', '6.glb', 'MK.glb'];
    for (const [name, count] of Object.entries(raw.inventory || {})) {
        integer(count, 0, 40, name);
        if (!allowed.includes(name) && count !== 0) throw new Error(`完成性GNN暂不支持${name}；请使用原规则搜索，不会自动改库存`);
    }
    const inventory = Object.fromEntries(allowed.map(name => [name, integer(raw.inventory?.[name] ?? 0, 0, 40, name)]));
    if (inventory['2.glb'] < 1 || inventory['MK.glb'] !== 1) throw new Error('完成性GNN需要2.glb起点和恰好1块MK');
    if (raw.lengthMode !== 'exact' || ![10, 12].includes(raw.minFunctionalCount)) throw new Error('完成性GNN第一版只支持恰好10或12块；其他长度请使用规则搜索');
    const length = raw.minFunctionalCount;
    if (Object.values(inventory).reduce((a,b) => a+b, 0) < length) throw new Error('库存不足以搭建指定长度');
    const cols = integer(raw.workspace?.gridCols, 4, 30, '列数');
    const rows = integer(raw.workspace?.gridRows, 4, 30, '行数');
    const speed = raw.idealSpeedCellsPerSecond;
    if (!Number.isFinite(speed) || speed <= 0 || speed > 10) throw new Error('理想速度必须大于0且不超过10');
    return { version: COMPLETION_WEB_VERSION, searchStrategy: 'completion-gnn', mode: 'free-duration',
        inventory, lengthMode: 'exact', minFunctionalCount: length, maxFunctionalCount: length,
        idealSpeedCellsPerSecond: speed, rootSeed: integer(raw.rootSeed, 0, 4294967295, '种子'),
        workspace: { gridCols: cols, gridRows: rows, gridCount: Math.max(cols, rows), minLayer: 0,
            maxLayer: integer(raw.workspace?.maxLayer, 0, 4, '层高'), maxFootprintCells: cols*rows, supportModelName: '1.glb' },
        beamWidth: integer(raw.beamWidth, 1, 16, '束宽'), maxNodes: integer(raw.maxNodes, 100, 5000, '搜索预算'),
        topK: integer(raw.topK, 1, 10, 'Top-K'), formalTrainingEligible: false };
}
