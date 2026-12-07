const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const {createHash} = require('node:crypto');
const file = path.resolve(__dirname, '../../apps/web/src/lib/resources.ts');
const source = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.ES2022, true);
const namespace = source.statements.find(ts.isModuleDeclaration);
const printer = ts.createPrinter();
const text = namespace.body.statements.filter(node => ts.isFunctionDeclaration(node)
    && ['gnnPhysicsSignature', 'verifiedKitResult'].includes(node.name.text))
    .map(node => printer.printNode(ts.EmitHint.Unspecified, node, source)).join('\n');
const context = {exports: {}, WCode: {canonical: JSON.stringify, sha256: value => createHash('sha256').update(value).digest('hex')}};
vm.runInNewContext(ts.transpileModule(text, {compilerOptions: {target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS}}).outputText, context);
const {gnnPhysicsSignature, verifiedKitResult} = context.exports;
const model = {catalogModelHashes: {one: 'mesh'}, rendered: {nativeEngineSHA256: 'engine', profile: {ball: {friction: .2}}, numericalSettings: {solver_frequency_hz: 3840}}};
const kit = {id: 'kit-01', version: 1, sha256: 'frozen-kit'};
const row = {kitId: kit.id, kitVersion: 1, kitSHA256: kit.sha256, projectId: 'project',
    stepStable: true, time_s: 1.125, relativeSpread: .04, resourceId: 'scheme', schemeSHA256: 'hash'};
const now = Date.parse('2026-11-17T00:00:00Z');
const index = {version: 'twelve-kit-local-refinement-v1', expiresAt: '2026-11-24T00:00:00Z', physicsSignature: gnnPhysicsSignature(model), kits: [row]};

test('verified result matches only its frozen kit, project and current physics', () => {
    assert.equal(verifiedKitResult(index, kit, model, 'project', now), row);
    for (const changedKit of [{...kit, id: 'other'}, {...kit, version: 2}, {...kit, sha256: 'edited'}]) {
        assert.equal(verifiedKitResult(index, changedKit, model, 'project', now), null);
    }
    assert.equal(verifiedKitResult(index, kit, model, 'other-project', now), null);
    const changedModel = structuredClone(model);
    changedModel.rendered.numericalSettings.solver_frequency_hz = 1920;
    assert.equal(verifiedKitResult(index, kit, changedModel, 'project', now), null);
});
test('expired, unqualified and incomplete results are excluded', () => {
    assert.equal(verifiedKitResult(index, kit, model, 'project', Date.parse(index.expiresAt)), null);
    assert.equal(verifiedKitResult({...index, expiresAt: 'invalid'}, kit, model, 'project', now), null);
    for (const changed of [{stepStable: false}, {relativeSpread: .051}, {time_s: null}, {schemeSHA256: ''}]) {
        assert.equal(verifiedKitResult({...index, kits: [{...row, ...changed}]}, kit, model, 'project', now), null);
    }
    assert.equal(verifiedKitResult(index, null, model, 'project', now), null);
});
