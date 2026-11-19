"""Audited splits preserve episode data and original/replay families."""

from collections import Counter
from copy import deepcopy
from itertools import cycle, islice

import numpy as np
import pytest

from core.datasets.audit import audit_dataset, read_audit_report, write_audit_report
from core.datasets.frames import LiteDatasetWriter, read_frames
from core.datasets.merge import ShardSummary, plan_merge
from core.datasets.split import split_dataset
from core.datasets.task_meta import list_sidecars, read_sidecar, write_sidecar
from core.generate.errors import AuditFailed, ConfigError
from core.generate.fingerprint import appearance_fp, episode_fp, traj_fp
from core.generate.manifest import Manifest, _read_generation_sources, write_plan_json
from core.generate.plan import attempt_seed
from core.generate.protocols import FrameLabels
from core.scripts import merge_shards
from core.tasks.stack_coverage import sidecar_cell
from test_v4_wp12_support import JOINTS, accepted_line, features, frame_arrays, make_sidecar, plan_json
from v4_support import harness as H

TASK = "stack_cubes"
RATIO = {"success": 2, "failure": 1, "recovery": 1}
CAMERA = "observation.images.front"


def _fingerprint(row, arrays):
    traj = traj_fp(arrays["action"], arrays["observation.state"],
                   {name: obj["position"][0] for name, obj in row["objects"].items()})
    appearance = appearance_fp({name: obj["color"] for name, obj in row["objects"].items()},
                               row["instruction"], None, None)
    row["fingerprints"].update(traj_fp=traj, appearance_fp=appearance, episode_fp=episode_fp(traj, appearance))


def _row(kind, i, mode, color, master_seed):
    row = make_sidecar(kind, index=i, n=8 + i % 3, task=TASK, colors=(color, "blue"), sets=("cubes", "cubes"),
                       tag=f"{master_seed}-{kind}-{i}", seed=attempt_seed(master_seed, TASK, kind, i))
    row["mode"] = mode
    second = row["objects"].pop("box")
    second["size_m"] = [0.02, 0.02, 0.02]
    row["objects"]["cube_1"] = second
    if mode == "pair":
        row["roles"] = {"target": "cube_0", "base": "cube_1"}
        second["role"] = "base"
    elif mode == "all":
        row["roles"] = {}
        row["stack_order"] = ["cube_1", "cube_0"]
        row["objects"]["cube_0"]["role"] = second["role"] = None
    else:
        third = deepcopy(second)
        third["color"], third["role"] = "yellow", "top"
        row["objects"]["cube_0"]["role"], second["role"] = "middle", "bottom"
        row["objects"]["cube_2"] = third
        row["roles"] = {"bottom": "cube_1", "middle": "cube_0", "top": "cube_2"}
    return row


def _write_dataset(root, entries, *, master_seed=0, native=None, mode_structure=None):
    if native is None:
        writer = LiteDatasetWriter(root, fps=30, joint_names=JOINTS)
    else:
        feature_spec = features()
        feature_spec[CAMERA] = {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channel"]}
        writer = native.create("local/split_fixture", 30, feature_spec, root=root, use_videos=True)
    rng = np.random.default_rng(master_seed)
    manifest = Manifest(root / "meta/generation_manifest.jsonl")
    for i, (kind, mode, color) in enumerate(entries):
        row = _row(kind, i, mode, color, master_seed)
        frames = frame_arrays(row, rng)
        _fingerprint(row, frames)
        for t in frames["frame_index"]:
            action, state = frames["action"][t], frames["observation.state"][t]
            stage, imitate = int(frames["label.stage"][t]), int(frames["label.imitate"][t])
            ee = frames["label.ee_pose"][t]
            if native is None:
                writer.add_frame(action, state, {}, row["instruction"], FrameLabels(stage, bool(imitate), ee))
            else:
                image = np.full((32, 32, 3), 30 * i + t, np.uint8)
                writer.add_frame({"action": action, "observation.state": state,
                                  "label.stage": np.array([stage], np.int64), "label.imitate": np.array([imitate], np.int64),
                                  "label.ee_pose": ee, CAMERA: image, "task": row["instruction"]})
        writer.save_episode()
        write_sidecar(root, row)
        manifest.append({**accepted_line(row), "mode": mode, "cell": list(sidecar_cell(row))})
    writer.finalize()
    plan = plan_json(task=TASK, master_seed=master_seed, config_sha=f"{master_seed:064x}")
    if mode_structure is not None:
        plan.update(task_toml_sha256=f"{master_seed + 1:064x}", task_mode_structure_sha256=mode_structure)
    write_plan_json(root, plan)
    _audit(root)
    return root


def _audit(root, source=None):
    report = audit_dataset(root, source_root=source)
    assert report.passed, [check for check in report.checks if not check["passed"]]
    write_audit_report(root, report)


def _rows(root):
    return [read_sidecar(root, index) for index in list_sidecars(root)]


def _check_split(source, dst, by, *, parent=None, complete=True):
    original = {row["fingerprints"]["episode_fp"]: row for row in _rows(source)}
    source_frames = read_frames(source)
    provenance = parent or source
    manifest = {line.episode_fp: line for line in Manifest(provenance / "meta/generation_manifest.jsonl").accepted()}
    families = Counter((row["source"] or row["fingerprints"])["episode_fp"] for row in original.values())
    assigned = set()
    for part in dst.iterdir():
        report = read_audit_report(part)
        assert report.passed and audit_dataset(part, source_root=parent).passed
        rows = _rows(part)
        frames = read_frames(part)
        assert sorted(frames) == list(range(len(rows)))
        expected_manifest = []
        old_indices = []
        found = Counter()
        for new, row in enumerate(rows):
            fp = row["fingerprints"]["episode_fp"]
            before = original[fp]
            old = before["episode_index"]
            old_indices.append(old)
            assert row == {**before, "episode_index": new}
            assert row[by] == part.name
            for column in frames[new]:
                np.testing.assert_array_equal(frames[new][column], source_frames[old][column])
            found[(row["source"] or row["fingerprints"])["episode_fp"]] += 1
            if row["source"] is None:
                expected_manifest.append({**manifest[fp].to_json(), "episode_index": new})
        assert old_indices == sorted(old_indices)
        assert set(found).isdisjoint(assigned)
        assert all(families[fp] == count for fp, count in found.items())
        assigned.update(found)
        assert [line.to_json() for line in Manifest(part / "meta/generation_manifest.jsonl").lines()] == expected_manifest
    if complete:
        assert assigned == families.keys()


@pytest.fixture
def source(tmp_path):
    return _write_dataset(tmp_path / "source", [(kind, mode, "red") for kind, mode in
                          zip(islice(cycle(RATIO), 6), ("all", "pair", "tower", "tower", "all", "pair"))])


@pytest.mark.parametrize("by", ["kind", "mode"])
def test_split_audits_and_preserves_frames_and_metadata(source, tmp_path, by):
    dst = tmp_path / by
    result = split_dataset(source, dst, by=by)
    assert sum(result.values()) == 6 and len(result) == 3
    _check_split(source, dst, by)


def test_audited_replays_trim_by_whole_parent_and_preserve_cell_minima(tmp_path):
    entries = [(kind, "pair", color) for kind, counts in zip(RATIO, [(10, 14), (5, 5), (5, 6)])
               for color, count in zip(("red", "yellow"), counts) for _ in range(count)]
    parent = _write_dataset(tmp_path / "original", entries)
    source = H.fake_dr(parent, tmp_path / "replayed", recolor=False)
    _audit(source, parent)
    dest = tmp_path / "trimmed"
    assert split_dataset(source, dest, by="kind", ratio=RATIO, source_root=parent) == {
        "success": 60, "failure": 30, "recovery": 30,
    }
    _check_split(source, dest, "kind", parent=parent, complete=False)
    for kind in RATIO:
        counts = Counter(sidecar_cell(row) for row in _rows(dest / kind) if row["source"] is None)
        expected = 10 if kind == "success" else 5
        assert counts == {("pair", 2, color, "blue"): expected for color in ("red", "yellow")}
    with pytest.raises(ConfigError, match="below its minimum"):
        split_dataset(source, tmp_path / "impossible", by="kind", ratio={"success": 1, "failure": 1, "recovery": 1},
                      source_root=parent)
    assert not (tmp_path / "impossible").exists()


def test_nested_grouping_and_refusals(source, tmp_path):
    destination = tmp_path / "by-attempt"
    assert split_dataset(source, destination, by="attempt.index") == {str(i): 1 for i in range(6)}
    with pytest.raises(ConfigError, match="already exists"):
        split_dataset(source, destination, by="kind")
    (source / "meta/audit_report.json").unlink()
    with pytest.raises(AuditFailed):
        split_dataset(source, tmp_path / "refused", by="kind")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("native", [False, True])
def test_independent_seed_merge_preserves_attempts_and_provenance(tmp_path, native):
    reader = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset if native else None
    entries = [("success", "pair", "red"), ("failure", "all", "red")]
    roots = [_write_dataset(tmp_path / f"seed-{seed}", entries, master_seed=seed,
                            native=reader, mode_structure="a" * 64) for seed in range(2)]
    shards = [ShardSummary.from_root(root) for root in roots]
    with pytest.raises(ConfigError, match="hashes differ"):
        plan_merge(shards)
    dest = tmp_path / "merged"
    assert merge_shards.main([*map(str, roots), "--independent-seeds", "--dst_root", str(dest),
                              "--repo_id", "local/merged"]) == 0
    _audit(dest)
    assert [plan["master_seed"] for plan in _read_generation_sources(dest)] == [0, 1]
    lines = Manifest(dest / "meta/generation_manifest.jsonl").accepted()
    assert Counter(line.attempt_index for line in lines) == {0: 2, 1: 2}
    assert len({line.seed for line in lines}) == 4
    split = tmp_path / "parts"
    assert split_dataset(dest, split, by="kind") == {"success": 2, "failure": 2}
    _check_split(dest, split, "kind")


def test_independent_seed_merge_refuses_different_mode_structure(tmp_path):
    entries = [("success", "pair", "red")]
    roots = [_write_dataset(tmp_path / f"seed-{seed}", entries, master_seed=seed,
                            mode_structure=symbol * 64) for seed, symbol in enumerate("ab")]
    dest = tmp_path / "merged"
    assert merge_shards.main([*map(str, roots), "--independent-seeds", "--dst_root", str(dest),
                              "--repo_id", "local/merged"]) == 1
    assert not dest.exists()


def test_native_parts_open_with_lerobot_reader(tmp_path):
    reader = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset
    entries = [("success", "pair", "red"), ("failure", "all", "red"), ("recovery", "tower", "red"),
               ("success", "all", "yellow")]
    source = _write_dataset(tmp_path / "native", entries, native=reader)
    dest = tmp_path / "parts"
    assert split_dataset(source, dest, by="kind") == {"success": 2, "failure": 1, "recovery": 1}
    _check_split(source, dest, "kind")
    before = reader("local/native", root=source, video_backend="pyav")
    offsets = np.cumsum([0, *(row["num_frames"] for row in _rows(source))])
    originals = {row["fingerprints"]["episode_fp"]: row for row in _rows(source)}
    for part in dest.iterdir():
        after = reader(f"local/{part.name}", root=part, video_backend="pyav")
        i = 0
        for row in _rows(part):
            original = originals[row["fingerprints"]["episode_fp"]]
            offset = offsets[original["episode_index"]]
            for t in range(row["num_frames"]):
                np.testing.assert_array_equal(after[i + t][CAMERA], before[int(offset + t)][CAMERA])
            i += row["num_frames"]
        assert len(after) == i
