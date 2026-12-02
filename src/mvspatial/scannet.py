"""ScanNet data access for the multi-view benchmark.

Three ScanNet sources are supported, probed in this order:

1. ``*.pth`` point clouds (``coord/color/semantic_gt20/instance_gt``) -- the
   only source that provides *both* instance labels and enough geometry to
   synthesise two arbitrary viewpoints.  1,513 labelled train/val scenes are
   available locally.
2. ``scans/<scene>/*.labels.ply`` + ``*.aggregation.json`` + ``*.segs.json``
   -- 10 fully annotated meshes without RGB-D frames.
3. ``tasks/scannet_frames_test/<scene>/color|depth|pose`` -- real photos for
   six *test* scenes.  ScanNet withholds test annotations, so these frames are
   used for qualitative figures only.

No function in this module ever puts a 3-D coordinate into a prompt;
coordinates are used offline for question construction and verification only.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .constants import IGNORED_LABELS, MIN_INSTANCE_POINTS, NYU20_LABELS


# ---------------------------------------------------------------------------
# Small data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneRef:
    """A pointer to one scene, before any heavy data is loaded."""

    scene_id: str
    split: str
    source: str  # 'pth' | 'mesh' | 'frames'
    path: Path

    @property
    def room_id(self) -> str:
        """ScanNet scene id without the capture suffix: ``scene0000_01`` -> ``scene0000``."""
        return self.scene_id.rsplit("_", 1)[0]


@dataclass
class Frame:
    """One RGB-D frame with a camera-to-world pose and intrinsics."""

    frame_id: str
    color_path: Path
    depth_path: Path | None
    pose_c2w: np.ndarray
    k_color: np.ndarray
    k_depth: np.ndarray
    width: int
    height: int


@dataclass
class SceneObject:
    """One annotated instance, with its cached point indices."""

    index: int
    label: str
    point_indices: np.ndarray
    min_xyz: np.ndarray
    max_xyz: np.ndarray
    centroid: np.ndarray
    n_points: int

    @property
    def extent(self) -> np.ndarray:
        return self.max_xyz - self.min_xyz

    @property
    def floor_gap(self) -> float:
        return float(self.min_xyz[2])

    def to_dict(self) -> dict:
        return {
            "index": int(self.index),
            "label": self.label,
            "n_points": int(self.n_points),
            "extent": [round(float(v), 3) for v in self.extent],
            "centroid": [round(float(v), 3) for v in self.centroid],
        }


@dataclass
class SceneData:
    scene_id: str
    split: str
    source: str
    points: np.ndarray  # (N, 3) float32, metres, +Z up
    colors: np.ndarray  # (N, 3) uint8
    instance: np.ndarray  # (N,) int32, -1 = unlabelled
    semantic: np.ndarray  # (N,) int16, NYU-20 index or -1
    label_names: dict[int, str] = field(default_factory=dict)
    frames: list[Frame] = field(default_factory=list)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    def objects(self, min_points: int = MIN_INSTANCE_POINTS, drop_ignored: bool = True) -> list[SceneObject]:
        """Group points by instance and return the usable objects.

        Instances are dropped when they are too small, when their label is
        background/vague, or when their extent is degenerate.
        """
        valid = self.instance >= 0
        if not valid.any():
            return []
        ids, counts = np.unique(self.instance[valid], return_counts=True)
        # ``np.argsort`` gives contiguous slices without repeated np.where calls.
        order = np.argsort(self.instance, kind="stable")
        sorted_ids = self.instance[order]
        out: list[SceneObject] = []
        for inst_id, count in zip(ids.tolist(), counts.tolist()):
            if count < min_points:
                continue
            label = self.label_names.get(inst_id, "object")
            if drop_ignored and label in IGNORED_LABELS:
                continue
            start = int(np.searchsorted(sorted_ids, inst_id, side="left"))
            idx = order[start : start + count]
            pts = self.points[idx]
            lo = pts.min(axis=0)
            hi = pts.max(axis=0)
            extent = hi - lo
            if float(extent[0] * extent[1] * extent[2]) < 1e-4:
                continue
            out.append(
                SceneObject(
                    index=int(inst_id),
                    label=label,
                    point_indices=idx.astype(np.int64),
                    min_xyz=lo,
                    max_xyz=hi,
                    centroid=pts.mean(axis=0),
                    n_points=int(count),
                )
            )
        # Biggest instances first: deterministic and keeps anchors stable.
        out.sort(key=lambda o: (-o.n_points, o.label, o.index))
        return out

    def meta(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "split": self.split,
            "source": self.source,
            "n_points": self.n_points,
            "n_instances": int(len(np.unique(self.instance[self.instance >= 0]))),
            "n_frames": len(self.frames),
            "labels": sorted(set(self.label_names.values())),
        }


# ---------------------------------------------------------------------------
# Instance-label grouping
# ---------------------------------------------------------------------------


def _remap_instance_labels(
    instance: np.ndarray,
    semantic: np.ndarray,
    label_names: dict[int, str] | None = None,
) -> dict[int, str]:
    """Assign every instance the majority semantic label of its points."""
    names: dict[int, str] = dict(label_names or {})
    valid = instance >= 0
    if not valid.any():
        return names
    # For each instance, the mode of semantic ids.  ``np.bincount`` per
    # instance would be slower; majority is enough for labels.
    order = np.argsort(instance[valid], kind="stable")
    inst_sorted = instance[valid][order]
    sem_sorted = semantic[valid][order]
    uniq, starts = np.unique(inst_sorted, return_index=True)
    ends = np.r_[starts[1:], len(inst_sorted)]
    for inst_id, start, end in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
        if inst_id in names:
            continue
        vals = sem_sorted[start:end]
        vals = vals[vals >= 0]
        if vals.size == 0:
            names[inst_id] = "object"
            continue
        counts = np.bincount(vals.astype(np.int64))
        sem_id = int(np.argmax(counts))
        names[inst_id] = NYU20_LABELS[sem_id] if sem_id < len(NYU20_LABELS) else "object"
    return names


# ---------------------------------------------------------------------------
# Source 1: .pth point clouds (torch.save payload)
# ---------------------------------------------------------------------------


def load_pth_payload(path: str | Path) -> dict:
    """Read a ScanNet ``.pth`` without requiring PyTorch.

    The local files were written with ``torch.save`` over a dict of NumPy
    arrays, so the NumPy payload is pickled inline and a plain ``pickle`` load
    works.  If a file really contains torch storages we fall back to torch.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        candidates = [n for n in ("archive/data.pkl", "data.pkl") if n in names]
        if not candidates:
            raise ValueError(f"{path}: not a torch zip archive")
        raw = zf.read(candidates[0])
    try:
        payload = pickle.load(io.BytesIO(raw))
    except Exception:
        # Torch is optional at runtime; only use it for exotic files.
        import torch  # type: ignore

        payload = torch.load(str(path), map_location="cpu")
        if not isinstance(payload, dict):
            raise
    if isinstance(payload, (tuple, list)):
        c = payload[1]
        if c.min() < 0.0:
            c = (c + 1.0) * 127.5
        payload = {
            "coord": payload[0],
            "color": c,
            "semantic_gt20": payload[2],
            "instance_gt": payload[3],
        }
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a dict payload, got {type(payload)!r}")
    return payload


def load_pth_scene(path: str | Path, split: str) -> SceneData:
    payload = load_pth_payload(path)
    for key in ("coord", "color"):
        if key not in payload:
            raise ValueError(f"{path}: missing '{key}'")
    points = np.asarray(payload["coord"], dtype=np.float32)
    colors = np.clip(np.asarray(payload["color"], dtype=np.float32), 0, 255).astype(np.uint8)
    if "instance_gt" not in payload:
        raise ValueError(f"{path}: missing 'instance_gt' (unlabelled/test scene)")
    instance = np.asarray(payload["instance_gt"], dtype=np.int32)
    semantic = np.asarray(payload.get("semantic_gt20", np.full(len(points), -1)), dtype=np.int16)
    scene_id = str(payload.get("scene_id") or Path(path).stem)
    if points.shape[0] != instance.shape[0]:
        raise ValueError(f"{path}: coord/instance length mismatch")
    label_names = _remap_instance_labels(instance, semantic)
    return SceneData(
        scene_id=scene_id,
        split=split,
        source="pth",
        points=points,
        colors=colors,
        instance=instance,
        semantic=semantic,
        label_names=label_names,
    )


# ---------------------------------------------------------------------------
# Source 2: annotated meshes
# ---------------------------------------------------------------------------


def read_ply_vertices(path: str | Path) -> dict[str, np.ndarray]:
    """Minimal binary-little-endian PLY vertex reader (no external deps)."""
    path = Path(path)
    with open(path, "rb") as fh:
        header_lines: list[bytes] = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        header = b"".join(header_lines).decode("ascii", errors="replace")
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")

        n_vertex = 0
        properties: list[tuple[str, str]] = []
        in_vertex = False
        for line in header.splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_vertex = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    continue
                properties.append((parts[2], parts[1]))

        type_map = {
            "char": "i1",
            "uchar": "u1",
            "int8": "i1",
            "uint8": "u1",
            "short": "i2",
            "ushort": "u2",
            "int16": "i2",
            "uint16": "u2",
            "int": "i4",
            "uint": "u4",
            "int32": "i4",
            "uint32": "u4",
            "float": "f4",
            "float32": "f4",
            "double": "f8",
            "float64": "f8",
        }
        fields = [(name, type_map[typ]) for name, typ in properties]
        dtype = np.dtype(fields)
        raw = fh.read(n_vertex * dtype.itemsize)
    if len(raw) != n_vertex * dtype.itemsize:
        raise ValueError(f"{path}: unexpected vertex block size")
    arr = np.frombuffer(raw, dtype=dtype)
    return {name: arr[name] for name, _ in fields}


def load_mesh_scene(scene_dir: str | Path, split: str = "unknown") -> SceneData:
    """Load one ``scans/<scene>`` folder (mesh vertices + instance grouping)."""
    scene_dir = Path(scene_dir)
    scene_id = scene_dir.name
    ply_candidates = [
        p for p in sorted(scene_dir.glob("*_vh_clean_2.labels.ply")) if not p.name.startswith("._")
    ] or [p for p in sorted(scene_dir.glob("*_vh_clean_2.ply")) if not p.name.startswith("._")]
    if not ply_candidates:
        raise FileNotFoundError(f"{scene_dir}: no *_vh_clean_2.ply")
    verts = read_ply_vertices(ply_candidates[0])
    points = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float32)
    colors = np.stack([verts["red"], verts["green"], verts["blue"]], axis=1).astype(np.uint8)

    agg_path = scene_dir / f"{scene_id}.aggregation.json"
    seg_candidates = [p for p in sorted(scene_dir.glob("*.segs.json")) if not p.name.startswith("._")]
    segs_path = seg_candidates[0] if seg_candidates else None
    if not agg_path.exists() or segs_path is None:
        raise FileNotFoundError(f"{scene_dir}: missing aggregation/segs json")

    aggregation = json.loads(agg_path.read_text(encoding="utf-8"))
    segs = json.loads(Path(segs_path).read_text(encoding="utf-8"))
    seg_indices = np.asarray(segs["segIndices"], dtype=np.int64)
    if seg_indices.shape[0] != points.shape[0]:
        raise ValueError(f"{scene_dir}: segIndices/vertex count mismatch")

    instance = np.full(points.shape[0], -1, dtype=np.int32)
    label_names: dict[int, str] = {}
    for group in aggregation.get("segGroups", []):
        inst_id = int(group.get("objectId", group.get("id", -1)))
        label = str(group.get("label", "object")).strip().lower() or "object"
        label_names[inst_id] = label
        for seg in group.get("segments", []):
            mask = seg_indices == int(seg)
            instance[mask] = inst_id
    semantic = np.full(points.shape[0], -1, dtype=np.int16)
    return SceneData(
        scene_id=scene_id,
        split=split,
        source="mesh",
        points=points,
        colors=colors,
        instance=instance,
        semantic=semantic,
        label_names=label_names,
    )


# ---------------------------------------------------------------------------
# Source 3: real RGB-D frames (test split, no annotations)
# ---------------------------------------------------------------------------


def _read_intrinsics(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8").strip().splitlines()[:3]:
        rows.append([float(x) for x in line.replace("\t", " ").split()[:4]])
    if len(rows) != 3:
        raise ValueError(f"{path}: bad intrinsics")
    return np.asarray(rows, dtype=np.float32)


def load_frames_scene(scene_dir: str | Path, split: str = "test") -> SceneData:
    """Load frames + a mesh (for context), but no instance annotations."""
    scene_dir = Path(scene_dir)
    scene_id = scene_dir.name
    color_dir = scene_dir / "color"
    pose_dir = scene_dir / "pose"
    if not color_dir.is_dir() or not pose_dir.is_dir():
        raise FileNotFoundError(f"{scene_dir}: missing color/pose")
    k_color = _read_intrinsics(scene_dir / "intrinsics_color.txt")
    depth_intr = scene_dir / "intrinsics_depth.txt"
    k_depth = _read_intrinsics(depth_intr) if depth_intr.exists() else k_color
    frames: list[Frame] = []
    for color_path in sorted(color_dir.glob("*.jpg")):
        if color_path.name.startswith("._"):
            continue
        fid = color_path.stem
        pose_path = pose_dir / f"{fid}.txt"
        if not pose_path.exists():
            continue
        pose = np.loadtxt(pose_path).astype(np.float32)
        if pose.shape != (4, 4):
            continue
        depth_path = scene_dir / "depth" / f"{fid}.png"
        width, height = _jpeg_size(color_path)
        frames.append(
            Frame(
                frame_id=fid,
                color_path=color_path,
                depth_path=depth_path if depth_path.exists() else None,
                pose_c2w=pose,
                k_color=k_color,
                k_depth=k_depth,
                width=width,
                height=height,
            )
        )
    # Frames are only qualitative here; empty geometry is explicit.
    return SceneData(
        scene_id=scene_id,
        split=split,
        source="frames",
        points=np.zeros((0, 3), dtype=np.float32),
        colors=np.zeros((0, 3), dtype=np.uint8),
        instance=np.zeros((0,), dtype=np.int32),
        semantic=np.zeros((0,), dtype=np.int16),
        label_names={},
        frames=frames,
    )


def _jpeg_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_pth(root: str | Path, splits: Sequence[str] = ("train", "val")) -> list[SceneRef]:
    root = Path(root)
    refs: list[SceneRef] = []
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.glob("*.pth")):
            if path.name.startswith("._"):
                continue
            refs.append(SceneRef(scene_id=path.stem, split=split, source="pth", path=path))
    return refs


def discover_mesh(root: str | Path) -> list[SceneRef]:
    root = Path(root)
    scans = root / "scans"
    refs: list[SceneRef] = []
    if not scans.is_dir():
        return refs
    for scene_dir in sorted(scans.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name.startswith("."):
            continue
        if not any(scene_dir.glob("*.aggregation.json")):
            continue
        refs.append(SceneRef(scene_id=scene_dir.name, split="unknown", source="mesh", path=scene_dir))
    return refs


def discover_frames(root: str | Path) -> list[SceneRef]:
    root = Path(root)
    frames_root = root / "tasks" / "scannet_frames_test"
    refs: list[SceneRef] = []
    if not frames_root.is_dir():
        return refs
    for scene_dir in sorted(frames_root.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name.startswith("."):
            continue
        refs.append(SceneRef(scene_id=scene_dir.name, split="test", source="frames", path=scene_dir))
    return refs


def load_scene(ref: SceneRef) -> SceneData:
    if ref.source == "pth":
        return load_pth_scene(ref.path, ref.split)
    if ref.source == "mesh":
        return load_mesh_scene(ref.path, ref.split)
    if ref.source == "frames":
        return load_frames_scene(ref.path, ref.split)
    raise ValueError(f"unknown scene source: {ref.source}")


def stable_bucket(text: str, buckets: int = 100) -> int:
    """Stable hash bucket, used to split by *room* rather than by capture."""
    digest = hashlib.md5(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % buckets


def select_scenes(
    refs: Iterable[SceneRef],
    max_scenes: int,
    seed: int = 4207,
    per_room: int = 1,
) -> list[SceneRef]:
    """Deterministically pick scenes while avoiding near-duplicate captures.

    ScanNet contains several captures of the same room (``scene0000_00``,
    ``_01``, ``_02``).  Keeping only ``per_room`` captures prevents a test
    scene from leaking into the dev set.
    """
    refs = [r for r in refs if r.source != "frames"]
    rng = np.random.RandomState(seed)
    grouped: dict[str, list[SceneRef]] = {}
    for ref in sorted(refs, key=lambda r: (r.split, r.scene_id)):
        grouped.setdefault(ref.room_id, []).append(ref)
    rooms = sorted(grouped)
    rng.shuffle(rooms)
    out: list[SceneRef] = []
    for room in rooms:
        picks = grouped[room][:per_room]
        out.extend(picks)
        if len(out) >= max_scenes:
            break
    return out[:max_scenes]
