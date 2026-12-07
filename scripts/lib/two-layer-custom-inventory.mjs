import assert from 'node:assert/strict';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
import {cubeRotations, quaternion} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {sha, stable} from '../../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';

const models = [...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'];

function fromExport(source, WTrack) {
    assert.equal(source.schema_version, 'block-kit-file@1');
    const data = WTrack.validateKit(source.data);
    return {name: source.name, counts: Object.fromEntries(data.items.map(item => {
        const id = item.definition.model_id ?? '';
        assert(id.startsWith('rendered/') && models.includes(id.slice(9)) && item.definition.kind === 'catalog',
            '套装只能使用本轮支持的渲染积木 1–12 和 MK');
        return [id.slice(9), item.quantity];
    }))};
}

export function customStocks(raw) {
    const {WTrack, modelMap} = renderedCatalog();
    const specs = Array.isArray(raw) ? raw : [raw];
    assert(specs.length > 0, '请提供至少一套库存');
    const seen = new Set();
    return specs.map((source, index) => {
        const {name, counts} = source.schema_version === 'block-kit-file@1' ? fromExport(source, WTrack) : source;
        assert(typeof name === 'string' && name.trim() && name.length <= 100, '请提供套装名称');
        assert(counts && typeof counts === 'object' && !Array.isArray(counts), '库存需要按型号提供数量');
        assert(Object.entries(counts).every(([key, value]) => models.includes(key) && Number.isInteger(value) && value >= 0),
            '库存只接受 1–12、MK 的非负整数数量');
        const inventory = Object.fromEntries(models.map(model => [model, counts[model] ?? 0]));
        assert(inventory.MK >= 1, name + ' 需要至少 1 块 MK 作为终点');
        assert.equal(Object.values(inventory).reduce((sum, n) => sum + n, 0), 16, name + ' 的积木总数需要为 16');
        const key = sha(stable(inventory));
        assert(!seen.has(key), '同批库存配比重复：' + name);
        seen.add(key);
        const items = Object.entries(inventory).filter(([, quantity]) => quantity > 0).map(([model, quantity]) => {
            const modelId = 'rendered/' + model;
            return {name: model, quantity, definition: {
                kind: 'catalog', model_id: modelId, model_sha256: modelMap.get(modelId).sha256,
            }};
        });
        const kit = WTrack.freezeKit({id: 'custom-stock-' + key.slice(0, 24),
            name: name.trim(), version: 1, status: 'active',
            data: {schema_version: 'block-kit@1', capacity: 16, description: '二层轨道自配库存', items}});
        return {code: String(index + 1).padStart(2, '0'), kit, inventory};
    });
}

const poses = cubeRotations().map(r => ({r, q: quaternion(r)}));

export function archivedDropOpening(row, inventory) {
    if (row.phase !== 'opening' || !row.observation.passed) return null;
    const {scheme, flight, structure} = row;
    const entities = scheme.instances.filter(instance => instance.id !== scheme.finish.instance_id).map(instance => {
        const pose = poses.find(({q}) => Math.abs(q.reduce((sum, v, axis) => sum + v * instance.quaternion_xyzw[axis], 0)) > 1 - 1e-10);
        assert(pose, '已验证开局的旋转不在原始立方体旋转集合内');
        return {id: instance.id, model: scheme.definitions[instance.definition_ref].model_id.slice(9),
            center_mm: instance.position_m.map(value => Math.round(value * 1000)), r: pose.r,
            quaternion_xyzw: instance.quaternion_xyzw};
    });
    const visits = row.visits.slice(0, -1);
    const state = {entities, visits, inventory};
    return {state, states: [state], flight, structure, key: row.key, seedOrigin: row.id};
}
