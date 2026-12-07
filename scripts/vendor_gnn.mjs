import assert from 'node:assert/strict';
import fs from 'node:fs';
import {syncBuiltinESMExports} from 'node:module';
import {resolve, relative, dirname, isAbsolute} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const platform = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const source = resolve(process.argv[2]);
const destination = resolve(platform, 'algorithms/track_gnn');
assert(source !== destination);
assert(fs.existsSync(resolve(source, 'scripts/serve-platform-gnn.mjs')));
assert(!fs.existsSync(destination), 'GNN runtime already exists');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const originalRead = fs.readFileSync;
const observed = new Set();
fs.readFileSync = function(file, ...args) {
    const value = originalRead.call(this, file, ...args);
    const path = file instanceof URL ? fileURLToPath(file) : String(file);
    const name = relative(source, resolve(path)).replaceAll('\\', '/');
    if (!name.startsWith('../') && !isAbsolute(name)) observed.add(name);
    return value;
};
syncBuiltinESMExports();
const {platformWebApi} = await import(pathToFileURL(resolve(source, 'scripts/lib/platform-web-v14.mjs')));
let metadata;
await platformWebApi({method: 'GET'}, {}, new URL('http://localhost/api/platform-gnn/model'), {
    jsonResponse(response, status, value) {assert.equal(status, 200); metadata = value;}
});
assert(metadata.rendered.fullPose3d);
fs.readFileSync = originalRead;
syncBuiltinESMExports();

// Dataset pins record the training audit. The platform checks a separate
// deployment manifest so serving the model needs only inference dependencies.
const modelProtocol = JSON.parse(originalRead(resolve(source, metadata.rendered.modelDirectory, 'protocol.json')));
const trainingAudit = new Set(Object.keys(modelProtocol.datasetPins));
const files = new Set([...observed].filter(name => !trainingAudit.has(name)));
const pending = ['scripts/serve-platform-gnn.mjs'];
const traversed = new Set();
function addTree(name) {
    const folder = resolve(source, name);
    for (const entry of fs.readdirSync(folder, {withFileTypes: true})) {
        if (entry.name === '__pycache__') continue;
        const child = name + '/' + entry.name;
        if (entry.isDirectory()) addTree(child);
        else files.add(child);
    }
}
function enqueue(name) {
    if (fs.existsSync(resolve(source, name)) && fs.statSync(resolve(source, name)).isFile()) {
        files.add(name);
        if (/\.(mjs|js|cjs|py)$/.test(name)) pending.push(name);
    }
}
function addModelDirectories(value) {
    if (typeof value === 'string' && value.startsWith('ml/experiments/')) {
        if (fs.existsSync(resolve(source, value)) && fs.statSync(resolve(source, value)).isDirectory()) addTree(value);
    } else if (value && typeof value === 'object') {
        for (const child of Object.values(value)) addModelDirectories(child);
    }
}
addModelDirectories(metadata);
while (pending.length) {
    const name = pending.pop();
    if (traversed.has(name)) continue;
    traversed.add(name);
    files.add(name);
    const text = originalRead(resolve(source, name), 'utf8');
    for (const match of text.matchAll(/(?:from\s*|import\s*\(|require\s*\(|import\s*)['"]([^'"\r\n]+)['"]/g)) {
        if (match[1].startsWith('.')) enqueue(relative(source, resolve(source, dirname(name), match[1])).replaceAll('\\', '/'));
    }
    for (const match of text.matchAll(/['"]((?:scripts|ml)\/[^'"\r\n]+\.(?:mjs|js|cjs|py))['"]/g)) enqueue(match[1]);
    for (const match of text.matchAll(/['"]((?:assets|ml\/experiments|output)\/[^'"\r\n]+)['"]/g)) {
        const path = resolve(source, match[1]);
        if (!fs.existsSync(path)) continue;
        if (fs.statSync(path).isFile()) enqueue(match[1]);
        else if (match[1].startsWith('ml/experiments/')) addTree(match[1]);
    }
    if (name.endsWith('.py')) {
        for (const match of text.matchAll(/^(?:from|import)\s+(\w+)/gm)) enqueue('ml/' + match[1] + '.py');
    }
}
for (const folder of ['assets/vendor/wemove-physics', 'assets/vendor/wemove-rendered',
    'assets/vendor/wemove-completion', 'assets/vendor/wemove-numerics', 'assets/models/edited']) addTree(folder);
for (const name of [...files]) {
    if (!name.startsWith('ml/experiments/')) continue;
    let folder = dirname(name).replaceAll('\\', '/');
    while (folder.startsWith('ml/experiments/')) {
        if (fs.existsSync(resolve(source, folder, 'review-manifest.json'))) {
            addTree(folder);
            break;
        }
        folder = dirname(folder).replaceAll('\\', '/');
    }
}
enqueue('assets/data/platform-web/v1/model.json');
for (const model of ['7.glb', '8.glb', '9.glb', '10.glb']) {
    enqueue('output/physical-nonuniform-pilot/v1/7e447119ce0cb01d/clearance-' + model + '.json');
}
for (const name of ['output-manifest.json', 'acceptance-fixtures.json']) {
    enqueue('output/extended-scope-runtime/p51-v1/497cdf91bc5e4f9c/' + name);
}
for (const name of fs.readdirSync(resolve(source, 'output/platform-web/v1/designs'))) {
    if (name.endsWith('.json')) files.add('output/platform-web/v1/designs/' + name);
}
// Manifest-listed model files are immutable checkpoint dependencies.
for (const name of [...files]) {
    if (!name.endsWith('/review-manifest.json')) continue;
    const manifest = JSON.parse(originalRead(resolve(source, name)));
    for (const member of Object.keys(manifest.files ?? {})) enqueue(dirname(name).replaceAll('\\', '/') + '/' + member);
}
fs.mkdirSync(destination, {recursive: true});
const originHashes = {};
for (const name of [...files].sort()) {
    assert(!name.startsWith('../') && !isAbsolute(name));
    const bytes = originalRead(resolve(source, name));
    const target = resolve(destination, name);
    fs.mkdirSync(dirname(target), {recursive: true});
    fs.writeFileSync(target, bytes, {flag: 'wx'});
    originHashes[name] = hash(bytes);
}
fs.writeFileSync(resolve(destination, 'package.json'), JSON.stringify({name: 'wemove-track-gnn', private: true, type: 'module'}, null, 2) + '\n');
const modelFile = resolve(destination, 'scripts/lib/rendered-pose3d-model-v1.mjs');
let model = originalRead(modelFile, 'utf8');
const previous = 'for(const[f,h]of Object.entries({...protocol.sourcePins,...protocol.datasetPins}))';
assert.equal(model.split(previous).length, 2);
model = model.replace(previous, 'for(const[f,h]of Object.entries(protocol.sourcePins))');
fs.writeFileSync(modelFile, model);
fs.writeFileSync(resolve(destination, 'metadata.json'), JSON.stringify(metadata, null, 2) + '\n');
const entries = Object.fromEntries([...files, 'package.json', 'metadata.json'].sort().map(name => {
    const bytes = originalRead(resolve(destination, name));
    return [name, {sha256: hash(bytes), bytes: bytes.length, upstreamSHA256: originHashes[name] ?? null}];
}));
const manifest = {schema_version: 'platform-gnn-runtime@1', modelId: metadata.rendered.modelId,
    checkpointModelId: metadata.rendered.checkpointModelId, entries,
    adaptation: 'Runtime model loader verifies inference source pins and reviewed checkpoints. Training dataset audit pins remain in the immutable checkpoint protocol. The platform service verifies this deployment manifest before accepting requests.',
    importedSearchRounds: [...files].filter(name => /^output\/platform-web\/v1\/designs\/[a-f0-9-]{36}\.json$/.test(name)).length};
fs.writeFileSync(resolve(destination, 'runtime-manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(JSON.stringify({destination, files: Object.keys(entries).length,
    bytes: Object.values(entries).reduce((sum, entry) => sum + entry.bytes, 0), importedSearchRounds: manifest.importedSearchRounds}));
