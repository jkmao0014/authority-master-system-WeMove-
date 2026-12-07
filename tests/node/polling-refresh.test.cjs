const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');

const file = path.resolve(__dirname, '../../apps/web/src/lib/resources.ts');
const source = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.ES2022, true);
const namespace = source.statements.find(ts.isModuleDeclaration);
const declaration = namespace.body.statements.find(node => ts.isFunctionDeclaration(node) && node.name.text === 'coalescePollingRefresh');
const printed = ts.createPrinter().printNode(ts.EmitHint.Unspecified, declaration, source);
const javascript = ts.transpileModule(printed, {compilerOptions: {target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS}}).outputText;
const context = {exports: {}};
vm.runInNewContext(javascript, context);
const coalescePollingRefresh = context.exports.coalescePollingRefresh;
function deferred() {
    let resolve;
    const promise = new Promise(done => {resolve = done;});
    return {promise, resolve};
}

test('periodic refreshes share the outstanding request and do not build a backlog', async () => {
    const gate = deferred();
    let calls = 0;
    const refresh = coalescePollingRefresh(async () => {calls++; await gate.promise;});
    const pending = refresh(false);
    for (let index = 0; index < 100; index++) assert.equal(refresh(false), pending);
    assert.equal(calls, 1);
    gate.resolve();
    await pending;
    assert.equal(calls, 1);
    await refresh(false);
    assert.equal(calls, 2);
});

test('manual refresh requests cause one follow-up load after the current response', async () => {
    const first = deferred(), second = deferred();
    let calls = 0;
    const refresh = coalescePollingRefresh(async () => {
        calls++;
        await (calls === 1 ? first.promise : second.promise);
    });
    const pending = refresh(false);
    assert.equal(refresh(), pending);
    assert.equal(refresh(), pending);
    first.resolve();
    await new Promise(done => setImmediate(done));
    assert.equal(calls, 2);
    for (let index = 0; index < 20; index++) refresh(false);
    second.resolve();
    await pending;
    assert.equal(calls, 2);
});

test('a failed refresh releases the request slot for a later retry', async () => {
    let calls = 0;
    const refresh = coalescePollingRefresh(async () => {
        calls++;
        if (calls === 1) throw Error('connection interrupted');
    });
    await assert.rejects(refresh(false), /connection interrupted/);
    await refresh(false);
    assert.equal(calls, 2);
});
