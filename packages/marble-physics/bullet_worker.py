"""Bullet rigid-body simulation for platform playback and physical training labels."""
import json
import math
import sys
from pathlib import Path

from panda3d import __version__
from panda3d.bullet import (
    BulletBoxShape, BulletRigidBodyNode, BulletSphereShape, BulletTriangleMesh,
    BulletTriangleMeshShape, BulletWorld,
)
from panda3d.core import NodePath, Point3, Quat, Vec3, loadPrcFileData

RULES = json.loads(Path(__file__).with_name("basin-witness.json").read_text(encoding="utf-8"))
PROFILE = "bullet-mesh-v1"
GRAVITY = (0, 0, -9.81)
OBSERVATION_HZ = 240
CLOCK = 3840
STOP = {"goal_tail_s": .65, "ground_tail_s": .30, "rest_s": .50, "safety_budget_s": 45}
loadPrcFileData("", "bullet-solver-iterations 8")


def static_mesh(positions):
    mesh = BulletTriangleMesh()
    for base in range(0, len(positions), 9):
        mesh.add_triangle(*(Point3(*positions[i:i + 3]) for i in range(base, base + 9, 3)))
    return BulletTriangleMeshShape(mesh, False)


def attach(world, name, shape, position, rotation=(0, 0, 0, 1), mass=0,
           friction=.2, restitution=.05):
    node = BulletRigidBodyNode(name)
    node.add_shape(shape)
    node.set_mass(mass)
    # Bullet combines the two surfaces' coefficients by multiplication.
    node.set_friction(math.sqrt(friction))
    node.set_restitution(math.sqrt(restitution))
    path = NodePath(node)
    path.set_pos(*position)
    path.set_quat(Quat(rotation[3], *rotation[:3]))
    world.attach_rigid_body(node)
    return node, path


def touching(world, ball, other):
    contacts = world.contact_test_pair(ball, other).get_contacts()
    return any(contact.get_manifold_point().get_distance() <= .00005 for contact in contacts)


def basin_observation(position, finish_path, radius):
    coords = finish_path.get_quat().conjugate().xform(position - finish_path.get_pos())
    x, y, z = (v * 1000 for v in coords)
    floor_gap = z - RULES["witness"]["floorLocalY"] - radius * 1000
    boundary = RULES["witness"]["boundary"]
    edges = zip(boundary, boundary[1:] + boundary[:1])
    clearance = min(
        ((bx - ax) * (-y - ay) - (by - ay) * (x - ax)) / math.hypot(bx - ax, by - ay)
        for (ax, ay), (bx, by) in edges
    )
    qualified = math.hypot(x, y) <= 14.4 and abs(floor_gap) <= .96 and clearance >= radius * 1000 - .96
    return {"qualified": qualified, "local_mm": [x, y, z], "floorGap_mm": floor_gap,
            "boundaryClearance_mm": clearance}


def simulate(scheme, meshes, endpoints, *, horizon=45, frequency=CLOCK, observe=False, substeps=False):
    """Simulate one layout using the shared platform mesh, ball and port contract."""
    if not endpoints.get("start"):
        raise ValueError("RELEASE_REQUIRED · 请设置滚珠释放端口")
    if not 1 <= len(meshes) <= 100:
        raise ValueError("SIMULATION_BUDGET · 仿真支持 1–100 块积木")
    if not 0 < horizon <= STOP["safety_budget_s"] or frequency not in (1920, CLOCK, 7680):
        raise ValueError("仿真步长或时限无效")
    config = scheme["ball"]
    radius = config["radius_m"]
    world = BulletWorld()
    world.set_gravity(Vec3(*GRAVITY))
    objects = {}
    shape_cache = {}
    for item in meshes:
        mesh_key = item["definition_ref"] if "definition_ref" in item else item["id"]
        if mesh_key not in shape_cache:
            shape_cache[mesh_key] = static_mesh(item["positions"])
        position = item["position_m"]
        rotation = item["quaternion_xyzw"]
        objects[item["id"]] = attach(world, item["id"], shape_cache[mesh_key], position, rotation,
                                    friction=config["friction"], restitution=config["restitution"])
    ground, ground_path = attach(world, "ground", BulletBoxShape(Vec3(10, 10, .005)),
                                 (0, 0, -.005), friction=.5, restitution=.02)
    start = endpoints["start"]
    slope = start["normal"]
    offset = radius + .001 if slope[2] > .5 else -radius * 1.6
    initial = [p + n * offset for p, n in zip(start["position_m"], slope)]
    ball, path = attach(world, "ball", BulletSphereShape(radius), initial,
                        mass=7800 * 4 * math.pi * radius**3 / 3,
                        friction=config["friction"], restitution=config["restitution"])
    ball.set_linear_velocity(Vec3(*(-n * config["initial_speed_mps"] for n in slope)))
    ball.set_linear_damping(.005)
    ball.set_angular_damping(.04)
    ball.set_ccd_motion_threshold(radius / 2)
    ball.set_ccd_swept_sphere_radius(radius * .9)

    finish = scheme.get("finish")
    finish_id = finish["instance_id"] if finish else None
    finish_instance = next((m for m in meshes if m["id"] == finish_id), None)
    definition = scheme["definitions"][finish_instance["definition_ref"]] if finish_instance else {}
    basin = definition.get("model_id") == RULES["policy"]["targetModel"]
    if basin:
        if definition.get("model_sha256") != RULES["policy"]["modelSHA256"]:
            raise ValueError("MK_GOAL_MESH_MISMATCH")
        if objects[finish_id][1].get_quat().xform(Vec3(0, 0, 1)).z < 1 - 1e-6:
            raise ValueError("MK_GOAL_UPRIGHT_REQUIRED · MK终点须保持盆口朝上")
    goal_position = Vec3(*endpoints["finish"]["position_m"]) if endpoints.get("finish") else None

    bounds = {}
    for item in meshes:
        coords = [item["positions"][i::3] for i in range(3)]
        target_path = objects[item["id"]][1]
        bounds[item["id"]] = (target_path.get_pos(), target_path.get_quat().conjugate(),
                              [min(axis) - radius / 2 for axis in coords],
                              [max(axis) + radius / 2 for axis in coords])
    trajectory, transitions, observations, solver = [], [], [], []
    touched, visited = {}, {}
    first_ground = goal = flight = last_contact = last_point = still_since = None
    outcome = "safety_limit"
    dt, steps = 1 / frequency, frequency // OBSERVATION_HZ
    elapsed, active, contacts, grounded = 0, None, [], False

    def velocities(t):
        return {"t": t, "p": list(path.get_pos()), "v": list(ball.get_linear_velocity()),
                "w": list(ball.get_angular_velocity())}

    def replay_frame():
        quat = path.get_quat()
        return {"t": elapsed, "p": list(path.get_pos()),
                "q": [quat.get_i(), quat.get_j(), quat.get_k(), quat.get_r()], "active_instance_id": active,
                "contact_instance_ids": list(contacts), "ground_contact": grounded}

    def record_flight(t, p, target):
        if flight and t - flight["start_s"] >= .025:
            transitions.append({"kind": "free_flight", **flight, "to_instance": target,
                                "end_s": t, "end_position_m": list(p),
                                "drop_m": flight["start_position_m"][2] - p[2]})

    if observe:
        observations.append({**velocities(0), "contacts": [], "ground": False})
    if substeps:
        solver.append(velocities(0))
    trajectory.append(replay_frame())
    for tick in range(1, math.ceil(horizon * OBSERVATION_HZ) + 1):
        if substeps:
            for index in range(steps):
                world.do_physics(dt, 1, dt)
                solver.append(velocities(((tick - 1) * steps + index + 1) / frequency))
        else:
            world.do_physics(steps * dt, steps, dt)
        elapsed = tick / OBSERVATION_HZ
        position = path.get_pos()
        if not all(map(math.isfinite, position)):
            raise ValueError("物理引擎输出非有限坐标")
        containing = []
        for name, (center, inverse, low, high) in bounds.items():
            xyz = inverse.xform(position - center)
            if all(a <= x <= b for a, x, b in zip(low, xyz, high)):
                containing.append(name)
                visited[name] = True
        contacts = sorted(name for name, (node, _) in objects.items() if touching(world, ball, node))
        touched.update(dict.fromkeys(contacts, True))
        grounded = touching(world, ball, ground)
        active = None if grounded else min(
            contacts or containing, key=lambda name: ((position - bounds[name][0]).length_squared(), name),
            default=None)
        if observe:
            observations.append({**velocities(elapsed), "contacts": contacts, "ground": grounded})
        on = contacts[0] if contacts else "ground" if grounded else None
        if on:
            record_flight(elapsed, position, on)
            flight, last_contact, last_point = None, on, list(position)
        elif flight is None and last_contact not in (None, "ground"):
            flight = {"from_instance": last_contact, "start_s": elapsed, "start_position_m": last_point}
        if (tick - 1) % 4 == 0:
            trajectory.append(replay_frame())
        if grounded and first_ground is None:
            first_ground = {"t": elapsed, "position_m": list(position)}
        if goal is None and goal_position is not None:
            observation = basin_observation(position, objects[finish_id][1], radius) if basin else None
            reached = ((finish_id in contacts and observation["qualified"]) if basin
                       else finish_id in visited and (position - goal_position).length() < radius * 1.6)
            if reached:
                goal = {"t": elapsed, "position_m": list(position), "instance_id": finish_id,
                        "port_id": finish["port_id"], "observation": observation,
                        "kind": "mesh-basin-floor-contact" if basin else "legacy-endpoint-distance"}
                if trajectory[-1]["t"] != elapsed:
                    trajectory.append(replay_frame())
        if position.z < -.08 or math.hypot(position.x, position.y) > 10:
            outcome = "left_workspace"
            break
        if first_ground and elapsed - first_ground["t"] >= STOP["ground_tail_s"]:
            outcome = "grounded"
            break
        if goal and elapsed - goal["t"] >= STOP["goal_tail_s"]:
            outcome = "goal_passed"
            break
        resting = (ball.get_linear_velocity().length() < .0015
                   and ball.get_angular_velocity().length() * radius < .0015 and (contacts or grounded))
        still_since = (elapsed if still_since is None else still_since) if resting else None
        if still_since is not None and elapsed - still_since > STOP["rest_s"]:
            outcome = "grounded" if grounded else "rested"
            break
    if trajectory[-1]["t"] != elapsed:
        trajectory.append(replay_frame())
    record_flight(elapsed, path.get_pos(), None)
    endings = {"rested": "滚珠已停稳", "grounded": "落地后观察完成", "goal_passed": "终点后观察完成",
               "safety_limit": "达到引擎安全预算", "left_workspace": "滚珠越出工作区"}
    result = {
        "schema_version": "marble-simulation@1", "engine": "Bullet / Panda3D " + __version__,
        "engine_revision": PROFILE, "physics_profile_id": PROFILE, "execution_mode": "simulation",
        "goal_event": goal, "reached": goal is not None, "goal_reached_at_s": goal["t"] if goal else None,
        "first_ground_contact": first_ground, "outcome": outcome,
        "status": ("passed" if goal else "failed") if goal_position is not None else "completed",
        "reason": ("已经过终点；" if goal else "未到达终点；") + endings[outcome]
                  if goal_position is not None else endings[outcome],
        "elapsed_s": elapsed, "time_step_s": dt, "observation_time_step_s": 1 / OBSERVATION_HZ,
        "solver_substeps": steps, "stop_policy": {**STOP, "safety_budget_s": horizon},
        "gravity_mps2": list(GRAVITY), "ground_plane_z_m": 0, "initial_position_m": initial,
        "expected_route_instances": list(dict.fromkeys(k.split("|")[0] for k in endpoints.get("route", []))),
        "touched_instances": list(touched), "visited_instances": list(visited), "required_instances": [],
        "geometric_connected": bool(endpoints.get("connected")), "transitions": transitions,
        "completion_policy": RULES["policy"], "goal_policy": "mesh-basin-floor-contact" if basin else "legacy-endpoint-distance",
        "termination": {"cause": outcome, "t": elapsed, "speed_mps": ball.get_linear_velocity().length(),
                        "angular_speed_rps": ball.get_angular_velocity().length()},
        "ball": config, "trajectory": trajectory,
        "checks": {"triangle_mesh_contacts": "run", "free_flight": "run", "ground_contacts": "run",
                   "goal_reached": ("passed" if goal else "failed") if goal_position is not None else "not_run",
                   "post_goal_dynamics": "run", "real_world_validation": "not_run"},
    }
    return {"simulation": result, "observations": observations, "solver": solver}


if __name__ == "__main__":
    try:
        request = json.loads(sys.stdin.buffer.read())
        result = simulate(request["scheme"], request["meshes"], request["endpoints"], **request.get("options", {}))
        sys.stdout.buffer.write(json.dumps({"ok": True, **result}, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except Exception as exc:
        sys.stdout.buffer.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
