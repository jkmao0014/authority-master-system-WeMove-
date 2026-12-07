import assert from 'node:assert/strict';
import {existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {randomSource} from './lib/single-layer-long-sampler.mjs';
import {customStocks} from './lib/two-layer-custom-inventory.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const read = path => JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
const seed = Number(process.argv[2] ?? 2026112101);
assert(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, '种子必须是非负 32 位整数');
const base = resolve(root, 'output/two-layer-formal-stock');
const directory = resolve(base, 'batch-' + seed);
const planFile = resolve(directory, 'plan.json');
const supplementOnly = process.argv.includes('--supplement-only');
if (existsSync(planFile)) {
    console.log('已保留本批正式库存划分 ' + directory);
    process.exit(0);
}

const models = [...Array.from({length: 12}, (_, index) => String(index + 1)), 'MK'];
const extraModels = models.slice(1, -1);
const stockKey = inventory => models.map(model => inventory[model] ?? inventory[model + '.glb'] ?? 0).join(',');
const known = new Set(read(resolve(root, 'output/gnn-cache/v1/api-cases.json')).map(row => stockKey(row.input.inventory)));
const customOutput = resolve(root, 'output/two-layer-custom-stock');
const addPlans = (path, filename, readStocks) => {
    if (!existsSync(path)) return;
    for (const folder of readdirSync(path)) {
        const source = resolve(path, folder, filename);
        if (!existsSync(source)) continue;
        for (const inventory of readStocks(read(source))) known.add(stockKey(inventory));
    }
};
addPlans(customOutput, 'report.json', report => report.kits.map(kit => kit.inventory));
addPlans(base, 'plan.json', plan => [...plan.forSupplement, ...plan.holdout].map(spec => spec.counts));

const legal = [];
for (const [firstIndex, first] of extraModels.entries()) {
    for (const [secondIndex, second] of extraModels.entries()) {
        if (secondIndex < firstIndex) continue;
        for (const third of extraModels.slice(secondIndex)) {
            const extras = [first, second, third];
            const counts = Object.fromEntries(models.map(model => [model, 1]));
            for (const model of extras) counts[model]++;
            legal.push({extras, counts, distinctExtraModels: new Set(extras).size});
        }
    }
}
assert.equal(legal.length, 286);

const random = randomSource(seed);
const categories = new Map([[3, '三块不同'], [2, '两块同号'], [1, '三块同号']]);
const forSupplement = [], holdout = [], remainingBeforeDraw = {};
const selectedPerCategory = supplementOnly ? 3 : 4;
const reservedPerCategory = supplementOnly ? 0 : 1;
for (const [distinct, label] of categories) {
    const eligible = legal.filter(spec => spec.distinctExtraModels === distinct && !known.has(stockKey(spec.counts)));
    remainingBeforeDraw[label] = eligible.length;
    assert(eligible.length >= selectedPerCategory + reservedPerCategory, label + '的未用库存不足');
    const ranked = eligible.map(spec => ({spec, draw: random()})).sort((a, b) => a.draw - b.draw);
    const named = ranked.slice(0, selectedPerCategory + reservedPerCategory).map(({spec}, index) => ({
        name: '正式' + (index < reservedPerCategory ? '留出' : '补样') + ' · ' + label + ' · ' + spec.extras.join('+'),
        ...spec,
    }));
    holdout.push(...named.slice(0, reservedPerCategory));
    forSupplement.push(...named.slice(reservedPerCategory));
}
const frozen = customStocks([...forSupplement, ...holdout]);
assert.equal(frozen.length, categories.size * (selectedPerCategory + reservedPerCategory));
assert(frozen.every(row => !known.has(stockKey(row.inventory))));
mkdirSync(directory, {recursive: true});
const write = (name, value) => writeFileSync(resolve(directory, name + '.json'), JSON.stringify(value, null, 2) + '\n');

write('supplement-inventories', forSupplement);
write('holdout-inventories', holdout);
write('plan', {seed, legalStockCount: legal.length, remainingBeforeDraw, forSupplement, holdout});
console.log('已抽取 ' + forSupplement.length + ' 套补样库存和 ' + holdout.length + ' 套留出库存，保存在 ' + directory);
