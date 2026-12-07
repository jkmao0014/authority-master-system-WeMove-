import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {sha} from '../algorithms/track_gnn/scripts/lib/platform-simulation.mjs';
const directory = resolve('output/gnn-fair-root-search/v1');
const read = file => JSON.parse(readFileSync(file));
const report = read(resolve(directory, 'report.json')), validation = read(resolve(directory, 'validation.json'));
assert(report.completed && validation.passed);
const folder = resolve(directory, 'exports');
mkdirSync(folder, {recursive: true});
const files = {}, table = [];
function copy(source, name) {
    const bytes = readFileSync(source);
    writeFileSync(resolve(folder, name), bytes);
    files[name] = sha(bytes);
}
for (const kit of report.kits) {
    const number = String(kit.kit).padStart(2, '0'), name = '随机' + number + '-本轮候选最佳.json';
    const result = kit.fair256, best = result.physical.find(row => row.label.status === 'success'
        && row.label.successfulEffectiveMotionTime_s === result.bestTime_s);
    assert(best);
    copy(resolve(directory, 'fair-256-' + number, 'best-scheme.json'), name);
    table.push(`| 随机${number} | ${(result.bestTime_s + Number.EPSILON).toFixed(3)} | ${best.total} | ${best.functional} | ${name} |`);
}
copy(resolve(directory, 'manual-auto-root-reference-scheme.json'), '手工参考-12块-1.575秒.json');
const readme = `# 12套库存搜索复测方案\n\n共13个方案JSON：12个来自本轮GNN引导搜索的候选池，另1个明确标明的手工参考。模型权重未重训，网页默认搜索未切换。这里的“本轮候选最佳”不表示所有搭法中的全局最长。\n\n` +
    `使用方法\n\n1. 在平台“虚拟搭建”中载入与文件同名的随机套装。\n2. 点击“导入方案”，选择相应JSON并验证导入。当前平台会保留已选套装并检查库存，起终点已包含在文件中。\n3. 点击“运行滚珠仿真”。\n\n` +
    `测试物理参数为重力9.81 m/s²、初速度0.85 m/s、摩擦0.2、恢复系数0.05、滚珠半径8 mm。下表统计有效到达时间，界面回放总时长可能还包含到达后的观察段。总积木数包括支撑，通行积木数包含MK、不含未通行支撑，同一块被复用只计一次。\n\n` +
    `| 套装 | 有效到达用时/秒 | 方案总块数 | 方案通行块数 | 文件 |\n| --- | ---: | ---: | ---: | --- |\n${table.join('\n')}\n\n` +
    `“手工参考-12块-1.575秒.json”使用随机01库存。它是在人工提供的轨道前缀上，由原生成器封口并通过同参数物理复核的参考，不是GNN自主生成成果，没有计入自动搜索成绩或训练集。\n\n` +
    `这些结果均为默认仿真频率下的单一参数验证，未新增三频稳定性训练入库或实物验收。详见同目录上级的验收报告。\n`;
writeFileSync(resolve(folder, 'README.md'), readme);
files['README.md'] = sha(readFileSync(resolve(folder, 'README.md')));
assert.equal(Object.keys(files).length, 14);
writeFileSync(resolve(directory, 'exports-manifest.json'), JSON.stringify({folder, planFiles: 13, automaticKitPlans: 12,
    manualReferencePlans: 1, files}, null, 2) + '\n');
console.log(JSON.stringify({folder, plans: 13, files: Object.keys(files).length}));
