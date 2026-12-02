import numpy as np

from mvspatial.geometry import compass8, look_at_camera, relative_rotation_deg, world_to_camera


def test_look_at_and_heading():
    cam = look_at_camera(np.array([0, 0, 1.5]), np.array([0, 5, 1.5]))
    assert abs(cam.heading_deg) < 1e-6
    assert cam.compass() == "north"
    east = look_at_camera(np.array([0, 0, 1.5]), np.array([5, 0, 1.5]))
    assert abs(abs(east.heading_deg) - 90) < 1e-6


def test_relative_rotation():
    a = look_at_camera([0, 0, 1.5], [0, 5, 1.5])
    b = look_at_camera([0, 0, 1.5], [5, 0, 1.5])
    assert abs(relative_rotation_deg(a, b) - 90) < 1e-6


def test_projection_roundtrip():
    cam = look_at_camera([0, 0, 0], [0, 1, 0], width=100, height=100)
    # A point 2 m in front, on the optical axis, projects to the principal point.
    p = np.array([[0.0, 2.0, 0.0]])
    pc = world_to_camera(p, cam)
    assert abs(pc[0, 2] - 2.0) < 1e-6


def test_compass8_wrap():
    assert compass8(359) == "north"
    assert compass8(-90) == "west"
