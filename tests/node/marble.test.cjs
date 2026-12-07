const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const ROOT = path.resolve(__dirname, '../..');
const { WTrack, WSource } = require(path.join(ROOT, 'packages/compiled/core.cjs'));
const modulePath = path.join(ROOT, 'apps/web/public/vendor/marble-sim.mjs');
const engine = import(pathToFileURL(modulePath));
const meshCache = new Map();

function meshes(scheme) {
  return scheme.instances.map(i => {
    const d = scheme.definitions[i.definition_ref];
    const key = JSON.stringify(d);
    if (!meshCache.has(key)) {
      if (d.kind === 'code') meshCache.set(key, WSource.geometry(WSource.decode(d.geometry_code), 'standard').positions);
      else {
        const bytes = fs.readFileSync(path.join(ROOT, 'apps/web/public', WTrack.model(d.model_id).mesh_url));
        const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4), positions = [];
        for (let n = 0; n < values.length; n += 6) positions.push(values[n], values[n + 1], values[n + 2]);
        meshCache.set(key, positions);
      }
    }
    return { ...i, positions: meshCache.get(key) };
  });
}
async function simulate(scheme) {
  const check = WTrack.check(scheme);
  return (await engine).simulate(scheme, meshes(scheme), {
    start: WTrack.endpoint(scheme, scheme.start), finish: scheme.finish ? WTrack.endpoint(scheme, scheme.finish) : null,
    route: check.route, connected: check.connected
  });
}

test('the process and browser use the packaged physics source', () => {
  assert.equal(fs.readFileSync(modulePath, 'utf8'), fs.readFileSync(path.join(ROOT, 'packages/marble-physics/simulate.mjs'), 'utf8'));
});

test('a checkpoint at the terminal block entrance allows travel through its lower channel', async () => {
  const scheme = WTrack.cascadeCrossPreset();
  scheme.finish = { instance_id: 'destination', port_id: 'x-:2' };
  const result = await simulate(scheme);
  assert.equal(result.reached, true);
  assert.ok(result.goal_event.t < 1.2);
  assert.ok(result.elapsed_s > result.goal_event.t + .1 && result.elapsed_s <= result.goal_event.t + .66);
  const after = result.trajectory.filter(f => f.t > result.goal_event.t);
  assert.ok(after.some(f => f.p[0] > .14 && f.p[0] < .17 && f.p[2] < .03));
  assert.ok(result.first_ground_contact.t > result.goal_event.t);
  assert.ok(result.trajectory.some(f => f.t > result.first_ground_contact.t && f.p[2] <= scheme.ball.radius_m + .001));
  assert.notEqual(result.outcome, 'reached_goal');
});

test('the side-hole destination is reached after the ball descends inside the cross block', async () => {
  const result = await simulate(WTrack.cascadeCrossPreset());
  assert.equal(result.reached, true);
  assert.equal(result.goal_event.port_id, 'x+:1');
  assert.ok(result.goal_event.position_m[2] < .031);
  assert.ok(result.trajectory.at(-1).t > result.goal_event.t);
  assert.equal(result.checks.post_goal_dynamics, 'run');
});

test('moving or clearing the finish marker never changes rigid-body motion', async () => {
  const marked = WTrack.cascadeCrossPreset(), observing = structuredClone(marked);
  observing.finish = null;
  const a = await simulate(marked), b = await simulate(observing);
  assert.equal(b.status, 'completed');
  assert.equal(b.goal_event, null);
  assert.equal(a.elapsed_s, b.elapsed_s);
  assert.deepEqual(a.trajectory.at(-1).p, b.trajectory.at(-1).p);
  const byTime = new Map(b.trajectory.map(f => [f.t, f]));
  for (const frame of a.trajectory) if (byTime.has(frame.t)) assert.deepEqual(frame.p, byTime.get(frame.t).p);
});

test('post-goal trajectories are deterministic for the same scheme', async () => {
  const s = WTrack.cascadeCrossPreset();
  const a = await simulate(s), b = await simulate(s);
  assert.deepEqual(a.trajectory, b.trajectory);
  assert.deepEqual(a.goal_event, b.goal_event);
});

test('ground contact permits a short visible tail before stopping', async () => {
  const result = await simulate(WTrack.cascadeCrossPreset());
  assert.ok(result.elapsed_s >= result.first_ground_contact.t + .295 && result.elapsed_s <= result.first_ground_contact.t + .31);
  const after = result.trajectory.filter(f => f.t > result.first_ground_contact.t);
  assert.ok(after.length >= 15);
  assert.ok(after.at(-1).p[0] > result.first_ground_contact.position_m[0] + .002);
});

test('a horizontal stationary ball terminates without a fabricated goal event', async () => {
  const result = await simulate(WTrack.preset(3, 0));
  assert.equal(result.reached, false);
  assert.equal(result.goal_event, null);
  assert.equal(result.outcome, 'rested');
  assert.ok(result.termination.speed_mps < .0015);
});

for (const angle of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) {
  test(`world Z projects upward and all basis projections remain unit at azimuth ${angle}`, () => {
    const axes = WTrack.screenAxes(angle, .6);
    assert.equal(axes.length, 3);
    assert.ok(Math.abs(axes[2].x) < 1e-12);
    assert.ok(axes[2].y < 0);
    for (const axis of axes) assert.ok(Math.abs(Math.hypot(axis.x, axis.y, axis.depth) - 1) < 1e-12);
  });
}

test('the orientation widget uses the same right-handed world frame as stored positions', () => {
  const axes = WTrack.screenAxes(0, .6);
  assert.ok(Math.abs(axes[0].x - 1) < 1e-12);
  assert.ok(Math.abs(axes[0].y) < 1e-12);
  assert.ok(Math.abs(axes[1].y + Math.sin(.6)) < 1e-12);
  const [a, b, c] = axes.map(v => [v.x, -v.y, v.depth]);
  const determinant = a[0] * (b[1]*c[2] - b[2]*c[1]) - a[1] * (b[0]*c[2] - b[2]*c[0]) + a[2] * (b[0]*c[1] - b[1]*c[0]);
  assert.ok(Math.abs(determinant - 1) < 1e-12);
  assert.ok(Math.abs(axes[2].y + Math.cos(.6)) < 1e-12);
});

test('the goal tail ends a longer track before reaching ground', async()=>{
  const s=WTrack.preset(10,.4);s.finish={instance_id:s.instances[1].id,port_id:'x+:2'};
  const result=await simulate(s);
  assert.equal(result.reached,true);assert.equal(result.outcome,'goal_passed');
  assert.ok(result.elapsed_s-result.goal_event.t>=.645&&result.elapsed_s-result.goal_event.t<=.66);
  assert.equal(result.first_ground_contact,null);
});
test('active block frames use actual instance identities and clear on ground',async()=>{
  const s=WTrack.cascadeCrossPreset(),r=await simulate(s),ids=new Set(s.instances.map(i=>i.id));
  const highlighted=new Set();
  for(const f of r.trajectory){
    if(f.active_instance_id){assert.ok(ids.has(f.active_instance_id));highlighted.add(f.active_instance_id)}
    for(const id of f.contact_instance_ids)assert.ok(ids.has(id));
    if(f.ground_contact)assert.equal(f.active_instance_id,null);
  }
  assert.ok(highlighted.size>=4);assert.ok(highlighted.has('destination'));
});
test('the engine tail policy is shared and duration metadata cannot prolong a run',async()=>{
  const s=WTrack.cascadeCrossPreset();const a=await simulate(s);s.ball.max_seconds=99999;
  const b=await simulate(s);assert.equal(a.elapsed_s,b.elapsed_s);
  assert.equal(b.stop_policy.ground_tail_s,.3);assert.equal(b.stop_policy.goal_tail_s,.65);
});
test('parameterized source tracks have nineteen millimeter sections',()=>{
  const curves=WSource.curves(WSource.defaultSpec());assert.ok(curves.tubes.length>0);
  assert.ok(curves.tubes.every(t=>Math.abs(t.radius*2000-19)<1e-9));
});
