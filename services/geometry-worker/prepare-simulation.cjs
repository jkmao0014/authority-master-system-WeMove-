const fs = require('node:fs');
const path = require('node:path');
const ROOT = path.resolve(__dirname, '../..');
const {WCode,WSource,WTrack} = require(path.join(ROOT, 'packages/compiled/core.cjs'));

module.exports = function prepareSimulation(rawScheme) {
  const scheme = WTrack.validate(rawScheme), check = WTrack.check(scheme);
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
  const endpoints = { start: WTrack.endpoint(scheme, scheme.start), finish: scheme.finish ? WTrack.endpoint(scheme, scheme.finish) : null, route: check.route, connected: check.connected };
  return {scheme, meshes, endpoints, check};
};
