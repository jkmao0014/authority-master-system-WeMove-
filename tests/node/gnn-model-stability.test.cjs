const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const file = path.resolve(__dirname, '../../scripts/compare_gnn_long_models.mjs');
const source = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.ES2022, true, ts.ScriptKind.JS);
const declaration = source.statements.find(node => ts.isFunctionDeclaration(node) && node.name.text === 'stableBest');
const printed = ts.createPrinter().printNode(ts.EmitHint.Unspecified, declaration, source);

function checker(failedFrequency) {
    const entry = {candidateId: 'sample', static: {plan: {name: 'plan'}, scheme: {name: 'scheme'}}};
    const label = {status: 'success', successfulEffectiveMotionTime_s: 1.5};
    const context = {assert, resolve: path.resolve, directory: 'comparison', root: 'experiment', process: {pid: 123},
        stable: JSON.stringify, sha: value => value, measure: async () => ({label}),
        existsSync: () => false, writeFileSync: () => {}, renameSync: () => {}, gzipSync: value => value,
        physicsSHA256: 'engine',
        checkExtensionAtFrequency: async (candidate, frequency) => ({originalSHA256: 'engine',
            record: candidate.static, label: frequency === failedFrequency
                ? {status: 'failure', successfulEffectiveMotionTime_s: null}
                : {status: 'success', successfulEffectiveMotionTime_s: frequency === 1920 ? 1.48 : 1.51}})};
    const check = vm.runInNewContext('(' + printed + ')', context);
    return () => check([entry], [{candidateId: entry.candidateId, label}]);
}
test('model comparison retains the canonical serializer while selecting a stable result', async () => {
    const result = await checker()();
    assert.equal(result.candidateId, 'sample');
    assert.equal(result.time_s, 1.5);
    assert.equal(result.checks[0].stable, true);
    assert.equal(result.checks[0].measurements.length, 3);
});
test('a failure at one solver frequency excludes that comparison candidate', async () => {
    const result = await checker(7680)();
    assert.equal(result.candidateId, null);
    assert.equal(result.time_s, 0);
    assert.equal(result.checks[0].stable, false);
});
