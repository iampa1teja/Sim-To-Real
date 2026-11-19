"""Split audited datasets while keeping replay families and their exact frames."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import gcd, lcm
from pathlib import Path
from shutil import copy2, rmtree
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from core.datasets._audit_record import _atomic_text, _read_audit, _require_current
from core.datasets.audit import audit_dataset, write_audit_report
from core.datasets.consolidate import consolidate
from core.datasets.streaming import _episode_tables
from core.datasets.task_meta import list_sidecars, read_sidecar, write_sidecar
from core.generate.errors import AuditFailed, ConfigError, SchemaError
from core.generate.manifest import Manifest
from core.tasks.stack_coverage import sidecar_cell
from core.utils.hashing import canonical_json

_MINIMUMS = {"success": 10, "failure": 5, "recovery": 5}


@dataclass(frozen=True)
class _Group:
    indices: tuple[int, ...]
    cell: tuple
    minimum: int

    @property
    def size(self):
        return len(self.indices)


def _sidecars(root):
    return {i: read_sidecar(root, i) for i in list_sidecars(root)}


def _field(row, path):
    value = row
    try:
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) and part.isdecimal() else value[part]
    except (KeyError, TypeError, IndexError) as exc:
        raise ConfigError(f"Episode {row['episode_index']} has no sidecar value at {path}") from exc
    return value


def _group_parts(rows, parents, by):
    families = defaultdict(list)
    for index, row in rows.items():
        parent = row["source"]
        fingerprint = (parent or row["fingerprints"] or {}).get("episode_fp")
        families[fingerprint if fingerprint is not None else index].append(index)
    parts, value_names = defaultdict(list), {}
    for fingerprint, indices in families.items():
        first = rows[indices[0]]
        parent = parents.get(fingerprint)
        if first["source"] is not None and parent is None:
            raise ConfigError(f"Episode {indices[0]} has no original in either source dataset")
        parent = parent or first
        if any(rows[index]["kind"] != parent["kind"] for index in indices):
            raise SchemaError(f"Episodes in source family {fingerprint} have different kinds")
        value = _field(parent, by)
        identity = canonical_json(value)
        raw_name = value if isinstance(value, str) else identity
        if not raw_name or raw_name in (".", ".."):
            raw_name = f"value-{identity}"
        name = quote(raw_name, safe="-_.")
        if len(name.encode()) > 240 or value_names.setdefault(name, identity) != identity:
            raise ConfigError(f"Sidecar values do not give distinct usable directory names at {by}")
        kind = parent["kind"]
        cell = (kind, *sidecar_cell(parent)) if parent["task"] == "stack_cubes" else (kind,)
        minimum = _MINIMUMS[kind] if parent["task"] == "stack_cubes" else 0
        parts[name].append(_Group(tuple(indices), cell, minimum))
    return parts


def _uniform_removal(groups, count):
    cells = defaultdict(list)
    for group in groups:
        cells[group.cell].append(group)
    removed = set()
    for _ in range(count):
        cell = max(cells, key=lambda key: (len(cells[key]) - cells[key][0].minimum if cells[key] else -1, key))
        if not cells[cell] or len(cells[cell]) <= cells[cell][0].minimum:
            raise ConfigError("The split ratio would take a coverage cell below its minimum")
        removed.update(cells[cell].pop().indices)
    return removed


def _variable_removals(groups):
    cells = defaultdict(list)
    for group in groups:
        cells[group.cell].append(group)
    counts = Counter(group.cell for group in groups)
    ordered = sorted(cells, key=lambda cell: (max(0, counts[cell] - cells[cell][0].minimum), cell))
    possible = {0: ()}
    for cell in ordered:
        members = cells[cell]
        budget = max(0, len(members) - members[0].minimum)
        choices = {(0, 0): ()}
        for group in members:
            for (size, used), removed in list(choices.items()):
                if used < budget:
                    choices.setdefault((size + group.size, used + 1), removed + group.indices)
        variations = {}
        for (size, used), removed in sorted(choices.items(), key=lambda item: item[0][1]):
            variations[size] = removed
        possible = {before + size: earlier + removed for size, removed in sorted(variations.items())
                    for before, earlier in possible.items()}
    return possible


def _trim(parts, ratio):
    if (not isinstance(ratio, dict) or ratio.keys() != parts.keys()
            or any(type(n) is not int or n < 1 for n in ratio.values())):
        raise ConfigError("Ratio must assign a positive integer to every split value")
    totals = {name: sum(group.size for group in groups) for name, groups in parts.items()}
    sizes = {group.size for groups in parts.values() for group in groups}
    scale = min(totals[name] // ratio[name] for name in parts)
    if len(sizes) == 1:
        size = sizes.pop()
        step = lcm(*(size // gcd(size, n) for n in ratio.values()))
        scale -= scale % step
        if scale == 0:
            raise ConfigError("No nonempty split with the requested ratio and intact episode families")
        return {name: _uniform_removal(groups, (totals[name] - scale * ratio[name]) // size)
                for name, groups in parts.items()}
    feasible = {name: _variable_removals(groups) for name, groups in parts.items()}
    for multiple in range(scale, 0, -1):
        remove = {name: totals[name] - ratio[name] * multiple for name in parts}
        if all(remove[name] in feasible[name] for name in parts):
            return {name: set(feasible[name][remove[name]]) for name in parts}
    raise ConfigError("No nonempty split preserves the ratio, family groups and coverage minima")


def _remap(table, name, values):
    column = table.schema.field(name)
    return table.set_column(table.schema.get_field_index(name), column, pa.array(values, type=column.type))


def _stats(rows):
    by_feature = defaultdict(list)
    for row in rows:
        episode = defaultdict(dict)
        for key, value in row.items():
            if key.startswith("stats/") and value is not None:
                name, measure = key[len("stats/"):].rsplit("/", 1)
                episode[name][measure] = np.asarray(value)
        for name, values in episode.items():
            by_feature[name].append(values)
    aggregated = {}
    for name, values in by_feature.items():
        means = np.stack([item["mean"] for item in values])
        weights = np.asarray([item["count"].sum() for item in values], dtype=float)
        weights = weights.reshape((-1,) + (1,) * (means.ndim - 1))
        total = int(weights.sum())
        mean = (means * weights).sum(axis=0) / total
        variance = np.stack([item["std"] ** 2 for item in values]) + (means - mean) ** 2
        measures = {"mean": mean, "std": np.sqrt((variance * weights).sum(axis=0) / total), "count": np.array([total]),
                    "min": np.min([item["min"] for item in values], axis=0),
                    "max": np.max([item["max"] for item in values], axis=0)}
        for key in values[0]:
            if key.startswith("q") and all(key in item for item in values):
                measures[key] = (np.stack([item[key] for item in values]) * weights).sum(axis=0) / total
        aggregated[name] = {key: value.tolist() for key, value in measures.items()}
    return aggregated


def _path(root, template, **fields):
    path = root / template.format(**fields)
    if not path.resolve().is_relative_to(root.resolve()):
        raise SchemaError(f"Dataset path escapes its root: {path}")
    return path


def _write_frames(source, dest, info, selected, frames, metadata):
    (dest / "meta").mkdir(parents=True)
    native = info["codebase_version"] != "v3.0-lite"
    data_path = info.get("data_path", "data/chunk-000/file-{file_index:06d}.parquet")
    camera_names = [name for name, feature in info["features"].items() if feature["dtype"] == "video"]
    chunks_size = info.get("chunks_size", 1000)
    offset = 0
    episodes = defaultdict(list)
    for new, old in enumerate(selected):
        table = frames[old]
        count = table.num_rows
        old_offset = table.column("index")[0].as_py()
        table = _remap(table, "episode_index", [new] * count)
        table = _remap(table, "index", range(offset, offset + count))
        chunk, file = divmod(new, chunks_size) if native else (0, new)
        path = _path(dest, data_path, chunk_index=chunk, file_index=file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        if native:
            row = {**metadata[old], "episode_index": new, "data/chunk_index": chunk, "data/file_index": file,
                   "dataset_from_index": offset, "dataset_to_index": offset + count,
                   "meta/episodes/chunk_index": chunk, "meta/episodes/file_index": 0}
            for key, shift in (("episode_index", new - old), ("index", offset - old_offset)):
                prefix = f"stats/{key}/"
                for field in row:
                    if field.startswith(prefix) and row[field] is not None and field[len(prefix):] not in ("std", "count"):
                        row[field] = (np.asarray(row[field]) + shift).tolist()
            for camera in camera_names:
                prefix = f"videos/{camera}/"
                fields = dict(video_key=camera, chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"])
                target = _path(dest, info["video_path"], **fields)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copy2(_path(source, info["video_path"], **fields), target)
            episodes[chunk].append(row)
        offset += count
    result = {**info, "total_episodes": len(selected)}
    if native:
        result.update(total_frames=offset, splits={"train": f"0:{len(selected)}"})
        copy2(source / "meta/tasks.parquet", dest / "meta/tasks.parquet")
        for chunk, rows in episodes.items():
            path = dest / f"meta/episodes/chunk-{chunk:03d}/file-000.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), path)
        _atomic_text(dest / "meta/stats.json", json.dumps(_stats([row for rows in episodes.values() for row in rows])))
    _atomic_text(dest / "meta/info.json", json.dumps(result, indent=2))


def _original_source(source, source_root, rows):
    if not any(row["source"] is not None for row in rows.values()):
        return None
    if source_root is not None:
        return Path(source_root)
    path = source / "meta/dr_replay_manifest.json"
    if path.is_file():
        original = json.loads(path.read_text()).get("args", {}).get("src_root")
        if original and Path(original).is_dir():
            return Path(original)
    return source


def split_dataset(src_root, dst_root, *, by, ratio=None, source_root=None):
    source, dest = Path(src_root), Path(dst_root)
    if dest.exists() or dest.is_symlink():
        raise ConfigError(f"Destination already exists: {dest}")
    _require_current(source, _read_audit(source))
    rows = _sidecars(source)
    if not rows:
        raise ConfigError("Source dataset has no episodes")
    original = _original_source(source, source_root, rows)
    parents = {row["fingerprints"]["episode_fp"]: row for row in (*rows.values(), *(_sidecars(original).values()
               if original is not None and original != source else ())) if row["source"] is None and row["fingerprints"]}
    parts = _group_parts(rows, parents, by)
    removed = _trim(parts, ratio) if ratio is not None else {}
    info = json.loads((source / "meta/info.json").read_text())
    frames = _episode_tables(source)
    metadata = {row["episode_index"]: row for file in (source / "meta/episodes").rglob("*.parquet")
                for row in pq.read_table(file).to_pylist()}
    provenance = source
    if original is not None and not (source / "meta/generation_manifest.jsonl").is_file():
        provenance = original
    manifest_path = provenance / "meta/generation_manifest.jsonl"
    manifest = {line.episode_fp: line for line in Manifest(manifest_path).accepted()}
    counts = {}
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for name, groups in parts.items():
            selected = sorted({index for group in groups for index in group.indices} - removed.get(name, set()))
            root = dest / name
            _write_frames(source, root, info, selected, frames, metadata)
            indices = {old: new for new, old in enumerate(selected)}
            for old, new in indices.items():
                write_sidecar(root, {**rows[old], "episode_index": new})
            for filename in ("generation_plan.json", "generation_sources.json"):
                path = provenance / "meta" / filename
                if path.is_file():
                    copy2(path, root / "meta" / filename)
            if manifest_path.is_file():
                payloads = []
                for old, new in indices.items():
                    row = rows[old]
                    if row["source"] is None and row["fingerprints"] is not None:
                        line = manifest.get(row["fingerprints"]["episode_fp"])
                        if line is not None:
                            payloads.append(canonical_json({**line.to_json(), "episode_index": new}) + "\n")
                _atomic_text(root / "meta/generation_manifest.jsonl", "".join(payloads))
            consolidate(root)
            report = audit_dataset(root, source_root=original)
            write_audit_report(root, report)
            if not report.passed:
                failed = [check["name"] for check in report.checks if not check["passed"]]
                raise AuditFailed(f"Split {name} failed audit: {', '.join(failed)}")
            counts[name] = report.episodes
    except BaseException:
        rmtree(dest)
        raise
    return counts
