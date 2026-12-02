"""Point-cloud rendering and per-view object observations.

The tasks need to know, for every candidate viewpoint, which objects are
visible, which are occluded, and by whom.  This module implements a
dependency-free z-buffer splatter so the benchmark can be rebuilt on a CPU
without OpenGL, CUDA or a detector.

Visibility statistics are *perception output* (derived from the rendered
depth buffer).  They are safe to show to the model; raw 3-D coordinates are
never serialised into prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import OCCLUSION_EPS_M
from .geometry import Camera, bbox_from_pixels, world_to_camera
from .scannet import SceneData, SceneObject


@dataclass
class RenderResult:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, inf where empty
    instance: np.ndarray  # (H, W) int32, -1 where empty
    coverage: float  # fraction of pixels with a point


@dataclass
class ObjectObservation:
    index: int
    label: str
    n_points: int
    in_frame: int
    visible: int
    visible_frac: float
    bbox: list[float] | None  # visible-pixels box (pixels)
    amodal_bbox: list[float] | None  # all in-frame pixels, incl. occluded parts
    occluders: dict[int, int] = field(default_factory=dict)  # occluder inst -> point count

    @property
    def occlusion_frac(self) -> float:
        if self.in_frame <= 0:
            return 0.0
        return 1.0 - self.visible / float(self.in_frame)

    def top_occluder(self) -> int | None:
        if not self.occluders:
            return None
        return max(self.occluders.items(), key=lambda kv: kv[1])[0]


@dataclass
class ViewObservation:
    camera: Camera
    objects: dict[int, ObjectObservation]

    def visible_objects(self, min_frac: float = 0.2) -> list[ObjectObservation]:
        return [o for o in self.objects.values() if o.visible_frac >= min_frac]

    def shared_objects(self, other: "ViewObservation", min_frac: float = 0.35) -> list[int]:
        out = []
        for idx, obs in self.objects.items():
            if obs.visible_frac >= min_frac and other.objects.get(idx) and other.objects[idx].visible_frac >= min_frac:
                out.append(idx)
        return sorted(out)


def _splat_indices(
    u: np.ndarray,
    v: np.ndarray,
    width: int,
    height: int,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flat pixel indices and the source-point index for a square splat."""
    idx_parts: list[np.ndarray] = []
    src_parts: list[np.ndarray] = []
    base_u = np.rint(u).astype(np.int64)
    base_v = np.rint(v).astype(np.int64)
    src = np.arange(len(u), dtype=np.int64)
    for dv in range(-radius, radius + 1):
        for du in range(-radius, radius + 1):
            uu = base_u + du
            vv = base_v + dv
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            if not ok.any():
                continue
            idx_parts.append(vv[ok] * width + uu[ok])
            src_parts.append(src[ok])
    if not idx_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(idx_parts), np.concatenate(src_parts)


def splat_render(
    points: np.ndarray,
    colors: np.ndarray,
    instance: np.ndarray,
    camera: Camera,
    radius: int = 2,
    background: int = 255,
) -> RenderResult:
    """Rasterise a coloured point cloud with a z-buffer."""
    height, width = camera.height, camera.width
    pts_cam = world_to_camera(points, camera)
    z = pts_cam[:, 2]
    valid = z > 1e-3
    u = np.full(len(points), np.nan, dtype=np.float64)
    v = np.full(len(points), np.nan, dtype=np.float64)
    k = camera.k.astype(np.float64)
    u[valid] = k[0, 0] * pts_cam[valid, 0] / z[valid] + k[0, 2]
    v[valid] = k[1, 1] * pts_cam[valid, 1] / z[valid] + k[1, 2]
    # Keep only points inside the image (a small margin avoids clipping artefacts).
    ok = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[ok], v[ok], z[ok]
    c = colors[ok]
    inst = instance[ok]

    rgb_flat = np.full((height * width, 3), background, dtype=np.uint8)
    depth_flat = np.full(height * width, np.inf, dtype=np.float32)
    inst_flat = np.full(height * width, -1, dtype=np.int32)
    if len(u) == 0:
        return RenderResult(
            rgb=rgb_flat.reshape(height, width, 3),
            depth=depth_flat.reshape(height, width),
            instance=inst_flat.reshape(height, width),
            coverage=0.0,
        )

    px, src = _splat_indices(u, v, width, height, radius)
    if len(px) == 0:
        return RenderResult(
            rgb=rgb_flat.reshape(height, width, 3),
            depth=depth_flat.reshape(height, width),
            instance=inst_flat.reshape(height, width),
            coverage=0.0,
        )
    zz = z[src]
    # Far to near, so the final write for a pixel is the nearest surface.
    order = np.argsort(-zz, kind="stable")
    flat_idx = px[order]
    depth_flat[flat_idx] = zz[order].astype(np.float32)
    inst_flat[flat_idx] = inst[src][order]
    rgb_flat[flat_idx] = c[src][order]
    covered = float(np.isfinite(depth_flat).mean())
    return RenderResult(
        rgb=rgb_flat.reshape(height, width, 3),
        depth=depth_flat.reshape(height, width),
        instance=inst_flat.reshape(height, width),
        coverage=covered,
    )


def observe_view(
    scene: SceneData,
    objects: list[SceneObject],
    camera: Camera,
    radius: int = 2,
    keep_rgb: bool = False,
) -> tuple[ViewObservation, RenderResult | None]:
    """Compute per-object visibility/occlusion for one camera pose."""
    height, width = camera.height, camera.width
    pts_cam = world_to_camera(scene.points, camera)
    z = pts_cam[:, 2]
    u = np.full(scene.n_points, np.nan, dtype=np.float64)
    v = np.full(scene.n_points, np.nan, dtype=np.float64)
    k = camera.k.astype(np.float64)
    ok = z > 1e-3
    u[ok] = k[0, 0] * pts_cam[ok, 0] / z[ok] + k[0, 2]
    v[ok] = k[1, 1] * pts_cam[ok, 1] / z[ok] + k[1, 2]
    in_frame = ok & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    render = splat_render(scene.points, scene.colors, scene.instance, camera, radius=radius) if keep_rgb else None
    depth = render.depth if render is not None else _depth_buffer(scene, camera, radius)
    inst_buf = render.instance if render is not None else _instance_buffer(scene, camera, radius)

    obs: dict[int, ObjectObservation] = {}
    for obj in objects:
        mask = in_frame[obj.point_indices]
        idx = obj.point_indices[mask]
        n_in = int(mask.sum())
        if n_in == 0:
            obs[obj.index] = ObjectObservation(
                index=obj.index,
                label=obj.label,
                n_points=obj.n_points,
                in_frame=0,
                visible=0,
                visible_frac=0.0,
                bbox=None,
                amodal_bbox=None,
            )
            continue
        zz = z[idx]
        uu = u[idx]
        vv = v[idx]
        pix = np.rint(vv).astype(np.int64) * width + np.rint(uu).astype(np.int64)
        pix = np.clip(pix, 0, depth.size - 1)
        buf_z = depth.reshape(-1)[pix]
        buf_i = inst_buf.reshape(-1)[pix]

        # A point is visible if the depth buffer at its pixel is not
        # significantly closer, or if the nearest surface belongs to itself.
        not_occluded = (~np.isfinite(buf_z)) | (buf_z >= zz - OCCLUSION_EPS_M) | (buf_i == obj.index)
        visible_pts = int(not_occluded.sum())

        occluders: dict[int, int] = {}
        if (~not_occluded).any():
            ids, counts = np.unique(buf_i[~not_occluded], return_counts=True)
            for oid, cnt in zip(ids.tolist(), counts.tolist()):
                if oid >= 0 and oid != obj.index:
                    occluders[int(oid)] = int(cnt)

        bbox = bbox_from_pixels(uu[not_occluded], vv[not_occluded], camera) if visible_pts else None
        amodal = bbox_from_pixels(uu, vv, camera)
        obs[obj.index] = ObjectObservation(
            index=obj.index,
            label=obj.label,
            n_points=obj.n_points,
            in_frame=n_in,
            visible=visible_pts,
            visible_frac=visible_pts / float(n_in),
            bbox=bbox,
            amodal_bbox=amodal,
            occluders=occluders,
        )
    return ViewObservation(camera=camera, objects=obs), render


def _buffer(scene: SceneData, camera: Camera, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth+instance buffers without RGB, used during camera search."""
    height, width = camera.height, camera.width
    pts_cam = world_to_camera(scene.points, camera)
    z = pts_cam[:, 2]
    valid = z > 1e-3
    u = np.full(scene.n_points, np.nan)
    v = np.full(scene.n_points, np.nan)
    k = camera.k.astype(np.float64)
    u[valid] = k[0, 0] * pts_cam[valid, 0] / z[valid] + k[0, 2]
    v[valid] = k[1, 1] * pts_cam[valid, 1] / z[valid] + k[1, 2]
    ok = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    depth_flat = np.full(height * width, np.inf, dtype=np.float32)
    inst_flat = np.full(height * width, -1, dtype=np.int32)
    if not ok.any():
        return depth_flat.reshape(height, width), inst_flat.reshape(height, width)
    px, src = _splat_indices(u[ok], v[ok], width, height, radius)
    if len(px) == 0:
        return depth_flat.reshape(height, width), inst_flat.reshape(height, width)
    zz = z[ok][src]
    order = np.argsort(-zz, kind="stable")
    depth_flat[px[order]] = zz[order].astype(np.float32)
    inst_flat[px[order]] = scene.instance[ok][src][order]
    return depth_flat.reshape(height, width), inst_flat.reshape(height, width)


def _depth_buffer(scene: SceneData, camera: Camera, radius: int) -> np.ndarray:
    return _buffer(scene, camera, radius)[0]


def _instance_buffer(scene: SceneData, camera: Camera, radius: int) -> np.ndarray:
    return _buffer(scene, camera, radius)[1]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def draw_annotations(
    rgb: np.ndarray,
    view: ViewObservation,
    path: str | Path,
    *,
    draw_ids: bool = True,
    keep_ids: set[int] | None = None,
) -> None:
    """Save an image with object boxes, ids and a north arrow.

    ``keep_ids`` limits the overlay to the objects a question actually asks
    about, which keeps the visual prompt readable for a multimodal model.
    """
    from PIL import Image, ImageDraw

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for idx, ob in sorted(view.objects.items()):
        if keep_ids is not None and idx not in keep_ids:
            continue
        if ob.bbox is None or ob.visible_frac < 0.15:
            continue
        x1, y1, x2, y2 = ob.bbox
        color = (220, 30, 30) if ob.visible_frac >= 0.5 else (230, 160, 20)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if draw_ids:
            tag = f"O{idx}"
            draw.rectangle([x1, max(0, y1 - 12), x1 + 8 * len(tag) + 4, y1], fill=color)
            draw.text((x1 + 2, max(0, y1 - 12)), tag, fill=(255, 255, 255))
    _draw_compass(draw, view.camera, img.width)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _draw_compass(draw, camera: Camera, width: int) -> None:
    """Draw a north arrow in the top-right corner (world +Y projected)."""
    import numpy as np

    r = camera.pose_c2w[:3, :3].astype(np.float64)
    north_cam = r.T @ np.asarray([0.0, 1.0, 0.0])
    ang = np.arctan2(north_cam[1], north_cam[0])  # screen: +x right, +y down
    cx, cy, length = width - 40, 40, 22
    dx = np.cos(ang) * length
    dy = np.sin(ang) * length
    draw.line([cx - dx, cy - dy, cx + dx, cy + dy], fill=(20, 90, 220), width=3)
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(20, 90, 220))
    draw.text((cx - 5, cy - 34), "N", fill=(20, 90, 220))
