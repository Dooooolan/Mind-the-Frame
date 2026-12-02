"""Shared constants for the multi-view ScanNet benchmark.

This module only knows the NYU-20 labels used by ScanNet's ``semantic_gt20``
field and the small set of geometric conventions shared by the multi-view
pipeline.
"""

from __future__ import annotations

# ScanNet NYU-20 classes.  ``semantic_gt20`` stores 0-based indices into this
# list (``-1`` means "unlabelled"), see
# https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py
NYU20_LABELS: tuple[str, ...] = (
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "shower curtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
)

# Classes that must never be used as question anchors.  ``wall``/``floor`` are
# background; ``otherfurniture`` is too vague to describe a unique object.
IGNORED_LABELS: frozenset[str] = frozenset({"wall", "floor", "ceiling", "otherfurniture", "object"})

# Objects that make poor "what occluded A?" answers: planar room parts and
# wall-mounted items tend to mean the camera is outside the room, not that a
# furniture item is blocking the target.
NON_OCCLUDER_LABELS: frozenset[str] = frozenset({"door", "window", "curtain", "picture", "wall", "floor"})

# Labels that are useful for support questions (they can carry other objects).
SUPPORT_LABELS: frozenset[str] = frozenset(
    {"table", "desk", "counter", "cabinet", "bed", "sofa", "bookshelf", "shelf", "dresser", "night stand"}
)

# Semantic-affordance templates for Task 3.  ScanNet has no reliable human
# pose annotations, so the semantic axis is instantiated as a
# function/affordance choice: which object would a person use for this action?
# The label -> function mapping is deliberately *not* shown to the model.
AFFORDANCE_TASKS: dict[str, dict] = {
    "sit": {"action": "sit down", "labels": ("chair", "sofa", "bed")},
    "cup": {"action": "put a cup down", "labels": ("table", "desk", "counter")},
    "sleep": {"action": "lie down and sleep", "labels": ("bed", "sofa")},
    "books": {"action": "store a stack of books", "labels": ("bookshelf", "cabinet")},
}

# Eight-wind compass used for the coarse camera-heading hint.
COMPASS8: tuple[str, ...] = (
    "north",
    "north-east",
    "east",
    "south-east",
    "south",
    "south-west",
    "west",
    "north-west",
)

# Fixed world axes for ScanNet: +X = east, +Y = north, +Z = up.
WORLD_EAST = (1.0, 0.0, 0.0)
WORLD_NORTH = (0.0, 1.0, 0.0)
WORLD_UP = (0.0, 0.0, 1.0)

# Camera convention: OpenCV (+X right, +Y down, +Z forward).
DEFAULT_FOV_DEG = 60.0
DEFAULT_IMAGE_SIZE = (640, 480)

# Tolerance used when deciding whether a point of object A is occluded by
# object B (metres).  Kept small because ScanNet point clouds are noisy.
OCCLUSION_EPS_M = 0.05

# Minimum number of points for an instance to be considered a real object.
MIN_INSTANCE_POINTS = 150

# Minimum world-space horizontal separation for a frame-shift question (m).
MIN_DIRECTION_SEPARATION_M = 0.5
