import * as RAPIER from './rapier.mjs';
export const PHYSICS_PROFILE = Object.freeze({"id":"rendered-unified-numerics-v1","gravity_mps2":[0,0,-9.81],"time_step_s":0.00026041666666666666,"solver_iterations":8,"allowed_linear_error_m":0.00005,"contact_frequency":300,"prediction_distance_m":0.002,"internal_edges_flags":152,"internal_edges_models":["edited/5","edited/6","edited/7","edited/8","edited/9","edited/10","edited/11"],"linear_damping":0.005,"angular_damping":0.04,"density_kgpm3":7800,"recommended_ball":{"radius_m":0.008,"initial_speed_mps":0.75,"friction":0.2,"restitution":0.05},"observation_time_step_s":0.004166666666666667,"solver_substeps":16,"internal_edges_scope":"all-static-triangle-meshes","solver_frequency_hz":3840,"observation_frequency_hz":240,"coordinate_rebase":false});
Object.freeze(PHYSICS_PROFILE.gravity_mps2);Object.freeze(PHYSICS_PROFILE.internal_edges_models);Object.freeze(PHYSICS_PROFILE.recommended_ball);
let initialization;
export const STOP_POLICY = Object.freeze({ goal_tail_s:0.65, ground_tail_s:0.30, rest_s:0.50, safety_budget_s:45 });
const vector = p => [p.x, p.y, p.z];
function localPoint(point, mesh) {
  const p = point.map((v, k) => v - mesh.position_m[k]);
  const q = mesh.quaternion_xyzw, u = [-q[0], -q[1], -q[2]];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const uv = cross(u, p), uuv = cross(u, uv);
  return p.map((v, k) => v + 2 * (q[3] * uv[k] + uuv[k]));
}

// Completion observation only: no impulses, forces, collider or solver changes.
export const COMPLETION_POLICY=Object.freeze({version:'rendered-MK-basin-stop-v1',targetModel:'rendered/MK',modelSHA256:"d42107d1e4ea9db0facc72a7088337391bc2f29ae9207f8ec06fdfdca0b22643",captureRadius_mm:14.4,floorTolerance_mm:.96,requiresUpright:true,otherGoals:'legacy-endpoint-distance',orderedRoute:'separate-task-observer'});
export const BASIN_WITNESS=Object.freeze({"version":"rendered-MK-mesh-basin-v1","assetSHA256":"d42107d1e4ea9db0facc72a7088337391bc2f29ae9207f8ec06fdfdca0b22643","meshSHA256":"6d281a74b67b6a6a37a425ec383fafcda0c4c00d250f3660564fe13f2a0251d1","floorLocalY":-16.00000075995922,"floorCellHeight":0.1666666508341829,"boundary":[[-18.99999938905239,0],[-18.694661557674408,-3.392580896615982],[-17.788464203476906,-6.676122080534697],[-16.31052792072296,-9.74508561193943],[-14.308358542621136,-12.50083651393652],[-11.846305802464485,-14.854798093438148],[-9.003505110740662,-16.731316223740578],[-5.871322937309742,-18.070073798298836],[-2.5504319928586483,-18.828045576810837],[0.8524319855496287,-18.98086816072464],[4.227898083627224,-18.523629754781723],[7.4674757197499275,-17.47102662920952],[10.46704314649105,-15.856891870498657],[13.1301898509264,-13.73310200870037],[15.371322631835938,-11.16792019456625],[17.118407413363457,-8.243790827691555],[18.31529475748539,-5.054699722677469],[18.92351172864437,-1.7031470779329538],[18.92351172864437,1.7031470779329538],[18.31529475748539,5.054699722677469],[17.118407413363457,8.243790827691555],[15.371322631835938,11.16792019456625],[13.1301898509264,13.73310200870037],[10.46704314649105,15.856891870498657],[7.4674757197499275,17.47102662920952],[4.227898083627224,18.523629754781723],[0.8524319855496287,18.98086816072464],[-2.5504319928586483,18.828045576810837],[-5.871322937309742,18.070073798298836],[-9.003505110740662,16.731316223740578],[-11.846305802464485,14.854798093438148],[-14.308358542621136,12.50083651393652],[-16.31052792072296,9.74508561193943],[-17.788464203476906,6.676122080534697],[-18.694661557674408,3.392580896615982]],"area_mm2":1128.03318804049,"centerDownRay":true});
export function basinGoalTarget(scheme,meshes){
 const finish=meshes.find(m=>m.id===scheme.finish?.instance_id),instance=scheme.instances.find(i=>i.id===scheme.finish?.instance_id),definition=instance&&scheme.definitions[instance.definition_ref];
 if(definition?.model_id!==COMPLETION_POLICY.targetModel)return null;
 if(definition.model_sha256!==COMPLETION_POLICY.modelSHA256)throw Error('MK_GOAL_MESH_MISMATCH');
 if(!finish)throw Error('MK_GOAL_MESH_MISSING');
 const q=finish.quaternion_xyzw,upZ=1-2*(q[0]*q[0]+q[1]*q[1]);
 if(upZ<1-1e-8)throw Error('MK_GOAL_UPRIGHT_REQUIRED · MK终点须保持盆口朝上');
 return finish;
}
export function basinGoalObservation(position_m,contacts,mesh,radius_m){
 const local=localPoint(position_m,mesh).map(x=>x*1000),radius=radius_m*1000,floorGap_mm=local[2]-BASIN_WITNESS.floorLocalY-radius;
 const p=[local[0],-local[1]],boundaryClearance_mm=Math.min(...BASIN_WITNESS.boundary.map((a,i)=>{const b=BASIN_WITNESS.boundary[(i+1)%BASIN_WITNESS.boundary.length],dx=b[0]-a[0],dy=b[1]-a[1];return(dx*(p[1]-a[1])-dy*(p[0]-a[0]))/Math.hypot(dx,dy);}));
 const qualified=contacts.includes(mesh.id)&&Math.hypot(local[0],local[1])<=14.4&&Math.abs(floorGap_mm)<=.96&&boundaryClearance_mm>=radius-.96;
 return{qualified,local_mm:local,floorGap_mm,boundaryClearance_mm};
}

/** Mesh contacts and gravity determine the ball's complete trajectory, including free flight. */
export async function simulate(scheme, meshes, endpoints, progress = () => {}, observe = () => {}) {
  if (!endpoints.start) throw new Error('RELEASE_REQUIRED · 请设置滚珠释放端口');
  if (!meshes.length || meshes.length > 100) throw new Error('SIMULATION_BUDGET · 仿真支持 1–100 块积木');
  initialization ||= RAPIER.init();
  await initialization;
  const world = new RAPIER.World({ x: 0, y: 0, z: -9.81 });
  world.timestep = PHYSICS_PROFILE.time_step_s;
  world.integrationParameters.numSolverIterations = 8;
  world.integrationParameters.normalizedAllowedLinearError = 0.00005;
  world.integrationParameters.contact_natural_frequency = PHYSICS_PROFILE.contact_frequency;
  world.integrationParameters.normalizedPredictionDistance = PHYSICS_PROFILE.prediction_distance_m;
  const ids = new Map(), touched = new Set(), visited = new Set(), transitions = [];
  const bounds = [];
  try {
    for (const item of meshes) {
      const p = item.position_m, q = item.quaternion_xyzw;
      const body = world.createRigidBody(RAPIER.RigidBodyDesc.fixed()
        .setTranslation(...p).setRotation({ x: q[0], y: q[1], z: q[2], w: q[3] }));
      const vertices = new Float32Array(item.positions);
      const indices = Uint32Array.from({ length: vertices.length / 3 }, (_, i) => i);
      const collider = world.createCollider(RAPIER.ColliderDesc.trimesh(vertices, indices, PHYSICS_PROFILE.internal_edges_flags)
        .setFriction(scheme.ball.friction).setRestitution(scheme.ball.restitution), body);
      ids.set(collider.handle, item.id);
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < vertices.length; i++) { const k = i % 3; min[k] = Math.min(min[k], vertices[i]); max[k] = Math.max(max[k], vertices[i]); }
      bounds.push({ ...item, min, max });
    }
    const ground = world.createCollider(RAPIER.ColliderDesc.cuboid(10, 10, 0.005)
      .setTranslation(0, 0, -0.005).setFriction(0.5).setRestitution(0.02));
    ids.set(ground.handle, 'ground');
    const radius = scheme.ball.radius_m;
    const n = endpoints.start.normal, a = endpoints.start.position_m;
    const initial = n[2] > 0.5
      ? a.map((x, i) => x + n[i] * (radius + 0.001))
      : a.map((x, i) => x - n[i] * (radius * 1.6));
    const body = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(...initial)
      .setLinvel(-n[0] * scheme.ball.initial_speed_mps, -n[1] * scheme.ball.initial_speed_mps, -n[2] * scheme.ball.initial_speed_mps)
      .setCcdEnabled(true).setLinearDamping(0.005).setAngularDamping(0.04));
    const sphere = world.createCollider(RAPIER.ColliderDesc.ball(radius).setDensity(7800)
      .setFriction(scheme.ball.friction).setRestitution(scheme.ball.restitution), body);
    const trajectory = [], goal = endpoints.finish?.position_m;
    const finishId = scheme.finish?.instance_id;
    const basinTarget=basinGoalTarget(scheme,meshes);
    const expectedRoute = [...new Set((endpoints.route || []).map(k => k.split('|')[0]))];
    let reached = false, goalEvent = null, outcome = 'safety_limit', elapsed = 0;
    let currentInstance = null, currentContacts = [], onGround = false;
    let firstGroundContact = null;
    let lastContact = null, lastContactPoint = null, flight = null, stillSince = null;
    const count = Math.ceil(STOP_POLICY.safety_budget_s * 240);
    const frame = () => { const p = body.translation(), q = body.rotation(); return { t: elapsed, p: vector(p), q: [q.x, q.y, q.z, q.w], active_instance_id:currentInstance, contact_instance_ids:[...currentContacts], ground_contact:onGround }; };
    const p=world.integrationParameters; const parameters={dt:p.dt,iterations:p.numSolverIterations,internalPgs:p.numInternalPgsIterations,frictionIterations:p.numAdditionalFrictionIterations,allowedError:p.normalizedAllowedLinearError,predictionDistance:p.normalizedPredictionDistance,erp:p.contact_erp,lengthUnit:p.lengthUnit,gravity:vector(world.gravity)};
    observe({t:0,p:vector(body.translation()),v:vector(body.linvel()),w:vector(body.angvel()),contacts:[],ground:false,parameters});
    trajectory.push(frame());
    for (let step = 0; step < count; step++) {
      for (let substep = 0; substep < PHYSICS_PROFILE.solver_substeps; substep++) world.step(); elapsed = (step + 1) / 240;
      const p = vector(body.translation());
      if (!p.every(Number.isFinite)) throw new Error('物理引擎输出非有限坐标');
      const contacts = new Set();
      world.contactPairsWith(sphere, other => {
        world.contactPair(sphere, other, manifold => {
          if (manifold.numSolverContacts() > 0) {
            const id = ids.get(other.handle); if (id) contacts.add(id);
            if (id && id !== 'ground') touched.add(id);
          }
        });
      });
      const containing = [];
      for (const b of bounds) {
        const local = localPoint(p, b);
        if (local.every((v, k) => v >= b.min[k] - radius * 0.5 && v <= b.max[k] + radius * 0.5)) { visited.add(b.id); containing.push(b); }
      }
      currentContacts = [...contacts].filter(id => id !== 'ground').sort();
      onGround = contacts.has('ground');
      const candidates = bounds.filter(b => currentContacts.includes(b.id));
      const occupied = candidates.length ? candidates : containing;
      occupied.sort((a,b) => Math.hypot(...a.position_m.map((v,k)=>v-p[k])) - Math.hypot(...b.position_m.map((v,k)=>v-p[k])) || a.id.localeCompare(b.id));
      currentInstance = onGround ? null : occupied[0]?.id || null;
      observe({t:elapsed,p:vector(body.translation()),v:vector(body.linvel()),w:vector(body.angvel()),contacts:[...currentContacts],ground:onGround});
      const onBlock = currentContacts[0];
      const on = onBlock || (contacts.has('ground') ? 'ground' : null);
      if (on) {
        if (flight && elapsed - flight.start_s >= 0.025) {
          transitions.push({ kind: 'free_flight', from_instance: flight.from_instance, to_instance: on,
            start_s: flight.start_s, end_s: elapsed, start_position_m: flight.start_position_m, end_position_m: p,
            drop_m: flight.start_position_m[2] - p[2] });
        }
        flight = null; lastContact = on; lastContactPoint = p;
      } else if (!flight && lastContact && lastContact !== 'ground') {
        flight = { from_instance: lastContact, start_s: elapsed, start_position_m: lastContactPoint };
      }
      if (step % 4 === 0) trajectory.push(frame());
      // Detection is observational; the short tail retains the final physical motion.
      const goalObservation=basinTarget?basinGoalObservation(p,currentContacts,basinTarget,radius):null;
      if (!reached && goal && (basinTarget?goalObservation.qualified:(visited.has(finishId) && Math.hypot(...p.map((v, k) => v - goal[k])) < radius * 1.6))) {
        reached = true;
        goalEvent = { t: elapsed, position_m: [...p], instance_id: finishId, port_id: scheme.finish.port_id, kind:basinTarget?'mesh-basin-floor-contact':'legacy-endpoint-distance', observation:goalObservation };
        if (trajectory.at(-1)?.t !== elapsed) trajectory.push(frame());
      }
      if (p[2] < -0.08 || Math.hypot(p[0], p[1]) > 10) { outcome = 'left_workspace'; break; }
      if (contacts.has('ground') && firstGroundContact === null)
        firstGroundContact = { t: elapsed, position_m: [...p] };
      if (firstGroundContact && elapsed - firstGroundContact.t >= STOP_POLICY.ground_tail_s) { outcome = 'grounded'; break; }
      if (goalEvent && elapsed - goalEvent.t >= STOP_POLICY.goal_tail_s) { outcome = 'goal_passed'; break; }
      const speed = Math.hypot(...vector(body.linvel()));
      const surfaceSpeed = Math.hypot(...vector(body.angvel())) * radius;
      if (speed < 0.0015 && surfaceSpeed < 0.0015 && contacts.size) stillSince ??= elapsed; else stillSince = null;
      if (stillSince !== null && elapsed - stillSince > STOP_POLICY.rest_s) {
        outcome = contacts.has('ground') ? 'grounded' : 'rested';
        break;
      }
      if (step % 120 === 0) { progress(step / count); await new Promise(resolve => setTimeout(resolve, 0)); }
    }
    const endings = { safety_limit:'达到引擎安全预算，未取得自然结束事件', goal_passed:'终点后观察完成', left_workspace:'滚珠越出工作区',
      grounded:'落地后观察完成', rested:'滚珠已停稳' };
    const reason = (goal ? (reached ? '已经过终点；' : '未到达终点；') : '') + endings[outcome];
    if (trajectory.at(-1)?.t !== elapsed) trajectory.push(frame());
    if (flight && elapsed - flight.start_s >= 0.025) transitions.push({ kind: 'free_flight', ...flight, to_instance: null,
      end_s: elapsed, end_position_m: vector(body.translation()), drop_m: flight.start_position_m[2] - body.translation().z });
    progress(1);
    return { schema_version: 'marble-simulation@1', engine: 'Rapier ' + RAPIER.version(),
      execution_mode: 'simulation', engine_revision: 'marble-physics@6-unified-numerics', physics_profile_id: PHYSICS_PROFILE.id, stop_policy:STOP_POLICY, reached, goal_event: goalEvent,
      goal_reached_at_s: goalEvent?.t ?? null, first_ground_contact: firstGroundContact,
      termination: { cause: outcome, t: elapsed, speed_mps: Math.hypot(...vector(body.linvel())),
        angular_speed_rps: Math.hypot(...vector(body.angvel())) }, status: goal ? (reached ? 'passed' : 'failed') : 'completed', reason, outcome,
      completion_policy:COMPLETION_POLICY, goal_policy:basinTarget?'mesh-basin-floor-contact':'legacy-endpoint-distance', elapsed_s: elapsed, time_step_s: PHYSICS_PROFILE.time_step_s, observation_time_step_s: 1 / 240, solver_substeps: PHYSICS_PROFILE.solver_substeps, gravity_mps2: [0, 0, -9.81], ground_plane_z_m: 0,
      touched_instances: [...touched], visited_instances: [...visited], required_instances: [], expected_route_instances: expectedRoute,
      geometric_connected: endpoints.connected === true, transitions, initial_position_m: initial,
      ball: {radius_m:scheme.ball.radius_m,initial_speed_mps:scheme.ball.initial_speed_mps,friction:scheme.ball.friction,restitution:scheme.ball.restitution}, trajectory,
      checks: { triangle_mesh_contacts: 'run', free_flight: 'run', ground_contacts: 'run',
        goal_reached: goal ? (reached ? 'passed' : 'failed') : 'not_run', post_goal_dynamics: 'run', real_world_validation: 'not_run' } };
  } finally { world.free(); }
}
