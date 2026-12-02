"""Camera/geometry primitives shared by question construction and rendering.

All world-space maths lives here and is used **offline**.  The prompt layer
(``evidence.py``) only receives 2-D boxes, labels, visibility flags and coarse
compass headings; it never receives ``x/y/z`` of an object or camera.

Conventions
-----------
* World frame: +X east, +Y north, +Z up (ScanNet).
* Camera frame: +X right, +Y down, +Z forward (OpenCV/ScanNet).
* ``Camera.pose_c2w`` maps camera coordinates to world coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import DEFAULT_FOV_DEG, DEFAULT_IMAGE_SIZE


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("cannot normalise a zero vector")
    return v / n


def intrinsics_from_fov(width: int, height: int, fov_deg: float = DEFAULT_FOV_DEG) -> np.ndarray:
    """Pinhole intrinsics for a horizontal FOV."""
    fx = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def look_at_camera(
    eye: np.ndarray,
    target: np.ndarray,
    width: int = DEFAULT_IMAGE_SIZE[0],
    height: int = DEFAULT_IMAGE_SIZE[1],
    fov_deg: float = DEFAULT_FOV_DEG,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> "Camera":
    """Build a camera at ``eye`` looking at ``target``, with world +Z up."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = normalize(target - eye)
    right = normalize(np.cross(forward, np.asarray(up, dtype=np.float64)))
    down = np.cross(forward, right)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return Camera(
        pose_c2w=pose.astype(np.float32),
        k=intrinsics_from_fov(width, height, fov_deg),
        width=width,
        height=height,
    )


@dataclass
class Camera:
    pose_c2w: np.ndarray  # 4x4
    k: np.ndarray  # 3x3
    width: int = DEFAULT_IMAGE_SIZE[0]
    height: int = DEFAULT_IMAGE_SIZE[1]
    camera_id: str = ""

    @property
    def eye(self) -> np.ndarray:
        return self.pose_c2w[:3, 3].astype(np.float64)

    @property
    def forward(self) -> np.ndarray:
        return self.pose_c2w[:3, 2].astype(np.float64)

    @property
    def heading_deg(self) -> float:
        """Clockwise angle from north, in degrees, in [-180, 180)."""
        f = self.forward
        return float(math.degrees(math.atan2(f[0], f[1])))

    def compass(self) -> str:
        return compass8(self.heading_deg)

    def to_dict(self) -> dict:
        return {
            "pose_c2w": [[round(float(v), 6) for v in row] for row in self.pose_c2w],
            "k": [[round(float(v), 4) for v in row] for row in self.k],
            "width": int(self.width),
            "height": int(self.height),
            "camera_id": self.camera_id,
            "heading_deg": round(self.heading_deg, 2),
            "compass": self.compass(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(
            pose_c2w=np.asarray(d["pose_c2w"], dtype=np.float32),
            k=np.asarray(d["k"], dtype=np.float32),
            width=int(d["width"]),
            height=int(d["height"]),
            camera_id=str(d.get("camera_id", "")),
        )


def compass8(heading_deg: float) -> str:
    # Heading 0 = north, +90 = east (clockwise).
    idx = int(round(float(heading_deg) / 45.0)) % 8
    return (
        "north",
        "north-east",
        "east",
        "south-east",
        "south",
        "south-west",
        "west",
        "north-west",
    )[idx]


def relative_rotation_deg(a: Camera, b: Camera) -> float:
    """Signed clockwise yaw from camera ``a`` to camera ``b`` in [-180, 180)."""
    d = (b.heading_deg - a.heading_deg + 180.0) % 360.0 - 180.0
    return float(d)


def angular_distance_deg(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def world_to_camera(points: np.ndarray, camera: Camera) -> np.ndarray:
    """Transform (N, 3) world points into the camera frame."""
    r = camera.pose_c2w[:3, :3].astype(np.float64)
    t = camera.pose_c2w[:3, 3].astype(np.float64)
    return (np.asarray(points, dtype=np.float64) - t) @ r


def project_points(points_cam: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project camera-frame points; returns ``u, v, z`` (NaN for invalid)."""
    pts = np.asarray(points_cam, dtype=np.float64)
    z = pts[:, 2]
    valid = z > 1e-3
    u = np.full(len(pts), np.nan, dtype=np.float64)
    v = np.full(len(pts), np.nan, dtype=np.float64)
    if valid.any():
        k = camera.k.astype(np.float64)
        x = pts[valid, 0] / z[valid]
        y = pts[valid, 1] / z[valid]
        u[valid] = k[0, 0] * x + k[0, 2]
        v[valid] = k[1, 1] * y + k[1, 2]
    return u, v, z


def project_world_points(points: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return project_points(world_to_camera(points, camera), camera)


def points_in_frame(u: np.ndarray, v: np.ndarray, camera: Camera, margin: int = 0) -> np.ndarray:
    return (
        np.isfinite(u)
        & np.isfinite(v)
        & (u >= -margin)
        & (u < camera.width + margin)
        & (v >= -margin)
        & (v < camera.height + margin)
    )


def bbox_from_pixels(u: np.ndarray, v: np.ndarray, camera: Camera) -> list[float] | None:
    ok = np.isfinite(u) & np.isfinite(v)
    if not ok.any():
        return None
    x1 = float(np.clip(np.min(u[ok]), 0, camera.width - 1))
    x2 = float(np.clip(np.max(u[ok]), 0, camera.width - 1))
    y1 = float(np.clip(np.min(v[ok]), 0, camera.height - 1))
    y2 = float(np.clip(np.max(v[ok]), 0, camera.height - 1))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def region_3x3(bbox: list[float], camera: Camera) -> str:
    """Coarse 3x3 region of a box, used as a non-oracle query locator."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    col = "left" if cx < camera.width / 3 else ("right" if cx > 2 * camera.width / 3 else "centre")
    row = "upper" if cy < camera.height / 3 else ("lower" if cy > 2 * camera.height / 3 else "middle")
    if row == "middle" and col == "centre":
        return "centre"
    if row == "middle":
        return col
    if col == "centre":
        return f"{row}-centre"
    return f"{row}-{col}"


# ---------------------------------------------------------------------------
# Object-level 3-D relations (offline ground truth only)
# ---------------------------------------------------------------------------


def aabb_xy_overlap(a: "SceneObjectLike", b: "SceneObjectLike") -> float:
    """Intersection-over-union of the two XY footprints."""
    ix = max(0.0, min(a.max_xyz[0], b.max_xyz[0]) - max(a.min_xyz[0], b.min_xyz[0]))
    iy = max(0.0, min(a.max_xyz[1], b.max_xyz[1]) - max(a.min_xyz[1], b.min_xyz[1]))
    inter = ix * iy
    area_a = max(1e-6, (a.max_xyz[0] - a.min_xyz[0]) * (a.max_xyz[1] - a.min_xyz[1]))
    area_b = max(1e-6, (b.max_xyz[0] - b.min_xyz[0]) * (b.max_xyz[1] - b.min_xyz[1]))
    return float(inter / (area_a + area_b - inter + 1e-9))


def is_supported_by(a: "SceneObjectLike", b: "SceneObjectLike", tol: float = 0.15) -> bool:
    """True when A rests on B: A's bottom is near B's top and footprints overlap."""
    if a.index == b.index:
        return False
    gap = float(a.min_xyz[2] - b.max_xyz[2])
    if not (-tol <= gap <= tol):
        return False
    if aabb_xy_overlap(a, b) < 0.2:
        return False
    # The supported object must not be larger than its support.
    if float(np.prod(a.extent[:2])) > 2.5 * float(np.prod(b.extent[:2])) + 1e-6:
        return False
    return True


class SceneObjectLike:
    """Structural type for functions above (avoids an import cycle)."""

    index: int
    min_xyz: np.ndarray
    max_xyz: np.ndarray
    extent: np.ndarray
