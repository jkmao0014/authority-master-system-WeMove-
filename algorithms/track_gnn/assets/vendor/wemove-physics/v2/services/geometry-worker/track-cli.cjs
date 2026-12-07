/** Process boundary for shared encoding, scheme validation and mesh-based simulation. */
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const ROOT = path.resolve(__dirname, '../..');
const { WCode, WSource, WTrack } = require(path.join(ROOT, 'packages/compiled/core.cjs'));
let text = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { text += chunk; if (Buffer.byteLength(text) > 2200000) { process.stderr.write('REQUEST_LIMIT'); process.exit(2); } });
process.stdin.on('end', async () => {
  try {
    const request = JSON.parse(text), op = request.operation;
    let result;
    if (op === 'decode') {
      const spec = WSource.decode(request.value, request.body || 'full');
      result = { spec, canonical_code: WSource.numeric(spec), legacy_code: WSource.legacy(spec), six_bit: WSource.sixInfo(spec), source_sha256: WSource.DATA.source_sha256 };
    } else if (op === 'encode') {
      const spec = WSource.validate(request.spec);
      result = { spec, canonical_code: WSource.numeric(spec), legacy_code: WSource.legacy(spec), six_bit: WSource.sixInfo(spec) };
    } else if (op === 'six') result = WSource.sixDecode(request.value, request.representation);
    else if (op === 'validate') result = WTrack.validate(request.scheme);
    else if (op === 'check') result = WTrack.check(request.scheme);
    else if (op === 'plan') result = WTrack.buildPlan(request.scheme);
    else if (op === 'preset') result = WTrack.preset(request.count || 3, request.initial_speed_mps ?? .26);
    else if (op === 'example') result = WTrack.example(request.id);
    else if (op === 'examples') result = WTrack.EXAMPLES.map(e => ({id:e.id,name:e.name,description:e.description,expected:e.expected,data:WTrack.example(e.id)}));
    else if (op === 'point-statistics') result = WSource.pointStatistics(request.body || 'full');
    else if (op === 'center-defaults') result = WTrack.centerDefaults();
    else if (op === 'kit-defaults') result = WTrack.kitDefaults();
    else if (op === 'validate-kit') result = WTrack.validateKit(request.data);
    else if (op === 'freeze-kit') result = WTrack.freezeKit(request.record);
    else if (op === 'inventory') result = WTrack.inventory(request.scheme);
    else if (op === 'validate-center') result = WTrack.validateCenterData(request.data);
    else if (op === 'structural-issues') result = WTrack.structuralIssues(request.scheme);
    else if (op === 'simulation-ready') result = WTrack.simulationReady(request.scheme);
    else if (op === 'simulate') {
      const scheme = WTrack.validate(request.scheme), check = WTrack.check(scheme);
      const readiness = WTrack.simulationReady(scheme);
      if (!readiness.ready) throw Error(readiness.reason);
      if (scheme.instances.length > 100) throw Error('仿真预算最多 100 个积木实例');
      const meshes = [], geometryCache = new Map();
      for (const i of scheme.instances) {
        const definition = scheme.definitions[i.definition_ref];
        const meshKey = WCode.canonical(definition);
        let positions = geometryCache.get(meshKey);
        if (positions) { meshes.push({ ...i, positions }); continue; }
        if (definition.kind === 'catalog') {
          const model = WTrack.model(definition.model_id);
          const bytes = fs.readFileSync(path.join(ROOT, 'apps/web/public', model.mesh_url));
          const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
          positions = []; for (let j = 0; j < values.length; j += 6) positions.push(values[j], values[j + 1], values[j + 2]);
        } else positions = WSource.geometry(WSource.decode(definition.geometry_code), 'standard').positions;
        geometryCache.set(meshKey, positions);
        meshes.push({ ...i, positions });
      }
      const moduleURL = pathToFileURL(path.join(ROOT, 'apps/web/public/vendor/marble-sim.mjs')).href;
      const { simulate } = await import(moduleURL);
      result = await simulate(scheme, meshes, { start: WTrack.endpoint(scheme, scheme.start), finish: scheme.finish ? WTrack.endpoint(scheme, scheme.finish) : null, route: check.route, connected: check.connected });
      result.scheme_hash = WCode.sha256(WCode.canonical(scheme));
      result.geometry_check = check;
    } else throw Error('UNSUPPORTED_OPERATION');
    process.stdout.write(JSON.stringify({ ok: true, data: result }));
  } catch (error) { process.stdout.write(JSON.stringify({ ok: false, error: { code: error.code || 'TRACK_VALIDATION_ERROR', message: error.message } })); process.exitCode = 1; }
});
