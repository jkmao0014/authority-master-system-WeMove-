"""Batch measure zero-speed platform schemes using the production Bullet simulator."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "packages/marble-physics"
sys.path.insert(0, str(PHYSICS))
from bullet_worker import PROFILE, simulate


def prepare(path):
    scheme = json.loads(path.read_text(encoding="utf-8-sig"))
    request = json.dumps({"operation": "prepare-simulation", "scheme": scheme}, allow_nan=False)
    result = subprocess.run(
        ["node", str(ROOT / "services/geometry-worker/track-cli.cjs")],
        input=request, encoding="utf-8", capture_output=True, timeout=30, cwd=ROOT,
    )
    output = json.loads(result.stdout)
    if not output["ok"]:
        raise ValueError(output["error"]["message"])
    return output["data"]


def measure(path):
    prepared = prepare(path)
    scheme, endpoints = prepared["scheme"], prepared["endpoints"]
    if scheme["ball"]["initial_speed_mps"] != 0 or endpoints["start"]["normal"][2] <= .5:
        raise ValueError("仅接受竖直向上释放端口和零初速度的重力起点")
    if not endpoints.get("finish"):
        raise ValueError("正式标注需要终点")
    result = simulate(scheme, prepared["meshes"], endpoints)["simulation"]
    time_s = result["goal_reached_at_s"]
    ground = result["first_ground_contact"]
    passed = time_s is not None and (ground is None or ground["t"] > time_s)
    return {
        "scheme_id": scheme["scheme_id"], "scheme_hash": prepared["scheme_hash"],
        "engine": result["engine"], "ball": result["ball"], "gravity_mps2": result["gravity_mps2"],
        "status": "success" if passed else "censored" if result["outcome"] == "safety_limit" else "failure",
        "goal_time_s": time_s if passed else None, "goal_event": result["goal_event"],
        "termination": result["termination"], "ground": ground,
        "route_order_verified": False, "real_world_validated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schemes", nargs="+", type=Path, help="方案 JSON 或包含方案的目录")
    args = parser.parse_args()
    files = []
    for item in args.schemes:
        files.extend(sorted(item.glob("*.json")) if item.is_dir() else [item])
    if not files:
        parser.error("未找到方案 JSON")
    revision = hashlib.sha256(
        (PHYSICS / "bullet_worker.py").read_bytes() + (PHYSICS / "basin-witness.json").read_bytes()
    ).hexdigest()
    errors = 0
    for path in dict.fromkeys(files):
        try:
            row = measure(path)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            row = {"status": "execution-error", "reason": str(exc)}
            errors += 1
        print(json.dumps({"source": str(path.resolve()), "physics_profile": PROFILE,
                          "physics_revision": revision, **row}, ensure_ascii=False, allow_nan=False))
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
