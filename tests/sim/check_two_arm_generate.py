"""Isaac acceptance of two-arm generation (V5 R-10 sim part, R-11, R-12). Run inside s2r-sim:

    s2r-entrypoint python tests/sim/check_two_arm_generate.py [--dst outputs/v5_two_arm_smoke] [--limit_attempts N]

Runs ``scripted_generate`` on configs/generate/two_arm_smoke.yaml (scenes/two_arm_table, task fixture fx2_handover from
tests/fixtures/tasks/two_arm) as a subprocess while polling ``meta/generation_progress.json``, then audits the dataset
and reports: accepted counts per kind, the success rate of the success kind (accepted / executed attempts), the
12 joint and 3 video checks, arm-to-arm contacts (the sum of ``arm_contacts`` over the sidecars, must be 0), the
progress snapshots seen mid-run and the wall time. The summary is printed as ``SUMMARY {json}``; exit code 0 only
when the audit passed, the dataset has 12 joints and 3 videos and there were no arm-to-arm contacts.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
TASK = "fx2_handover"
POLL_S = 5.0
# The fixture handover is tuned for these home joints (tests/fixtures/scenes/fx_two_arm). scenes/two_arm_table rests the
# arms in the SO-101 initial pose, where the guard holds the receiver back at the meeting point, so the smoke runs on a
# copy of that scene with the fixture home (outputs/ is gitignored). --repo_scene_home uses the repo scene unchanged.
FIXTURE_HOME = "Rotation = 0.0\nPitch = -0.5\nElbow = 0.1\nWrist_Pitch = 1.2\nWrist_Roll = 0.0\nJaw = -0.1"


def scene_copy(dst):
    """``dst/scenes/two_arm_table/scene.toml``: the repo scene with the fixture's home joints."""
    import re
    text = (REPO / "scenes/two_arm_table/scene.toml").read_text()
    block = re.compile(r"(\[scene\.arms\.home_joints\][^\n]*\n)(?:[A-Za-z_]+ = [^\n]*\n)+")
    if not block.search(text):
        raise SystemExit("scenes/two_arm_table/scene.toml has no [scene.arms.home_joints] block to replace")
    folder = dst / "scenes" / "two_arm_table"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.toml").write_text(block.sub(lambda m: m.group(1) + FIXTURE_HOME + "\n", text, count=1))
    return folder


def snapshot(path):
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return {key: state.get(key) for key in ("status", "accepted", "rejected", "skipped", "attempts", "current_attempt",
                                            "eta_s", "elapsed_s", "last_error", "summary")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO / "configs/generate/two_arm_smoke.yaml"))
    parser.add_argument("--dst", default=str(REPO / "outputs/v5_two_arm_smoke"))
    parser.add_argument("--limit_attempts", type=int, default=0)
    parser.add_argument("--repo_scene_home", action="store_true", help="use scenes/two_arm_table unchanged")
    parser.add_argument("--keep", action="store_true", help="resume an existing dataset instead of starting fresh")
    args = parser.parse_args(argv)
    dst = Path(args.dst)
    if dst.exists() and not args.keep:
        shutil.rmtree(dst)
    root = dst / TASK
    extra = {} if args.repo_scene_home else {"S2R_SCENE_DIR": str(scene_copy(dst.parent / (dst.name + "_scene")))}
    env = {**os.environ, "S2R_TASKS_DIR": str(REPO / "tests/fixtures/tasks/two_arm"), **extra,
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    command = [sys.executable, "-m", "sim.generate.scripted_generate", "--config_path", args.config,
               "--dst_root", str(dst)]
    if args.limit_attempts:
        command += ["--limit_attempts", str(args.limit_attempts)]
    started = time.time()
    process = subprocess.Popen(command, env=env, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines, snapshots = [], []
    import threading
    reader = threading.Thread(target=lambda: [lines.append(line) for line in process.stdout], daemon=True)
    reader.start()
    last = None
    while process.poll() is None:
        time.sleep(POLL_S)
        state = snapshot(root / "meta" / "generation_progress.json")
        if state is not None and state != last:
            snapshots.append({"t_s": round(time.time() - started, 1), **state})
            print(f"[progress t={snapshots[-1]['t_s']}s] {state['summary']}", flush=True)
            last = state
    reader.join(timeout=10)
    wall = time.time() - started
    sys.stdout.write("".join(lines[-60:]))
    result = {"returncode": process.returncode, "wall_s": round(wall, 1), "progress_snapshots_mid_run": len(snapshots),
              "progress_first_last": [snapshots[0], snapshots[-1]] if snapshots else []}
    final = snapshot(root / "meta" / "generation_progress.json")
    result["progress_final"] = final
    ok = process.returncode == 0 and final is not None
    if (root / "meta" / "info.json").exists():
        from core.datasets.audit import audit_dataset, write_audit_report
        from core.datasets.task_meta import list_sidecars, read_sidecar
        from core.generate.manifest import Manifest
        from core.generate.protocols import AttemptStatus
        info = json.loads((root / "meta" / "info.json").read_text())
        names = info["features"]["action"]["names"]
        videos = {key: len(list((root / "videos" / key).rglob("*.mp4"))) for key in info["features"]
                  if key.startswith("observation.images.")}
        report = audit_dataset(root)
        write_audit_report(root, report)
        sidecars = [read_sidecar(root, i) for i in list_sidecars(root)]
        manifest = Manifest(root / "meta" / "generation_manifest.jsonl").lines()
        success_lines = [line for line in manifest if line.kind.value == "success" and line.status is not AttemptStatus.SKIPPED]
        accepted = {}
        for sc in sidecars:
            accepted[sc["kind"]] = accepted.get(sc["kind"], 0) + 1
        contacts = sum(sc.get("arm_contacts", 0) for sc in sidecars)
        result.update(
            audit_passed=report.passed, audit_failed_checks=[c for c in report.checks if not c["passed"]],
            episodes=len(sidecars), accepted_by_kind=accepted,
            success_rate=round(sum(l.status is AttemptStatus.ACCEPTED for l in success_lines) / max(1, len(success_lines)), 3),
            success_attempts=len(success_lines), joint_names=names, joints=len(names), videos=videos,
            video_streams=sum(1 for n in videos.values() if n > 0), arm_contacts=contacts,
            min_arm_distance_m=min((sc["min_arm_distance_m"] for sc in sidecars if "min_arm_distance_m" in sc), default=None),
            failure_labels=[(sc["failure_mode"], sc["failure_arm"], sc["failure_stage"]) for sc in sidecars if sc["kind"] == "failure"],
            guard_interventions=sum(sc["guard"]["interventions"] for sc in sidecars if "guard" in sc),
            rejected=dict(final["rejected"]) if final else None)
        ok = ok and report.passed and len(names) == 12 and result["video_streams"] == 3 and contacts == 0 and bool(sidecars)
    else:
        ok = False
        result["error"] = "no dataset was written"
    result["passed"] = bool(ok)
    print("SUMMARY " + json.dumps(result, sort_keys=True, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
