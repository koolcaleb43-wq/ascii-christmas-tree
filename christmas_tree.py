"""
3D ASCII Christmas Tree Animation (Pygame + NumPy)

A point-cloud 3D Christmas tree rendered as a shaded ASCII character grid:
- Slowly spinning evergreen tree with tiered pine branches
- Circular snowy base
- 3D faceted gold star topper
- Red spiral garland
- Wrapped gift boxes with gold cross-ribbons and bows
- Glossy 3D spherical ornaments popping in one by one
- Twinkling highlights and falling snow

Controls:
    Space   Pause / resume animation
    R       Restart animation from the beginning
    Left/Right  Nudge rotation speed slower / faster
    Esc     Quit
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pygame

# ---------------------------------------------------------------------------
# Window & ASCII grid settings (high-detail grid + smooth 60 FPS)
# ---------------------------------------------------------------------------
CELL_W = 6
CELL_H = 7
GRID_W = 146
GRID_H = 122
WINDOW_W = GRID_W * CELL_W
WINDOW_H = GRID_H * CELL_H
OFFSET_X = 0
OFFSET_Y = 0
TARGET_FPS = 120

# Balanced ASCII ramp from sparse/dim to dense/bright
ASCII_RAMP = " .:-=+*#%@MW&8"

# Animation timeline (seconds)
LOOP_DURATION = 20.5
TREE_T0 = 0.0
TREE_DUR = 2.4
BASE_T0 = 0.9
BASE_DUR = 1.8
STAR_T0 = 1.9
STAR_DUR = 1.2
GARLAND_T0 = 2.6
GARLAND_DUR = 2.4
GIFT_T0 = 3.2
ORN_T0 = 4.6
ORN_STEP = 0.19
ORN_DUR = 0.95
SPIN_SPEED = 0.44  # radians / second

GROUND_Y = -1.28

# ---------------------------------------------------------------------------
# Material / color tags
# ---------------------------------------------------------------------------
MAT_PINE = 0
MAT_PINE_DARK = 1
MAT_SNOW = 2
MAT_STAR = 3
MAT_GARLAND = 4
MAT_GIFT_PURPLE = 5
MAT_GIFT_GREEN = 6
MAT_GIFT_RED = 7
MAT_GIFT_BLUE = 8
MAT_RIBBON = 9
MAT_ORN_RED = 10
MAT_ORN_GOLD = 11
MAT_ORN_BLUE = 12
MAT_ORN_PINK = 13
MAT_ORN_SILVER = 14
MAT_TRUNK = 15
MAT_LIGHT = 16

# Base RGB palette (bright, saturated colors that pop on pure black)
PALETTE = np.array(
    [
        [44, 198, 72],    # MAT_PINE
        [24, 134, 48],    # MAT_PINE_DARK
        [198, 224, 240],  # MAT_SNOW
        [255, 214, 72],   # MAT_STAR
        [235, 62, 58],    # MAT_GARLAND
        [136, 78, 215],   # MAT_GIFT_PURPLE
        [46, 178, 78],    # MAT_GIFT_GREEN
        [226, 56, 52],    # MAT_GIFT_RED
        [52, 128, 242],   # MAT_GIFT_BLUE
        [252, 206, 72],   # MAT_RIBBON
        [242, 62, 56],    # MAT_ORN_RED
        [255, 194, 58],   # MAT_ORN_GOLD
        [68, 152, 255],   # MAT_ORN_BLUE
        [245, 126, 186],  # MAT_ORN_PINK
        [228, 238, 248],  # MAT_ORN_SILVER
        [128, 82, 46],    # MAT_TRUNK
        [255, 236, 168],  # MAT_LIGHT (warm fairy lights)
    ],
    dtype=np.float32,
)

# ---------------------------------------------------------------------------
# Easing & rotation helpers
# ---------------------------------------------------------------------------
def rot_y(pts: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    m = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return pts @ m.T


def ease_out_cubic(x: np.ndarray) -> np.ndarray:
    inv = 1.0 - x
    return 1.0 - inv * inv * inv


def ease_out_back(x: np.ndarray) -> np.ndarray:
    c1 = 1.70158
    c3 = c1 + 1.0
    t = x - 1.0
    return 1.0 + c3 * t * t * t + c1 * t * t


def normalize_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-6)


# ---------------------------------------------------------------------------
# Geometry generators
# ---------------------------------------------------------------------------
def sphere_points(
    center: Tuple[float, float, float],
    radius: float,
    step: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n_lat = max(5, int(math.pi * radius / step))
    pts = []
    norms = []
    c = np.array(center, dtype=np.float32)
    for i in range(n_lat + 1):
        phi = -0.5 * math.pi + math.pi * (i / n_lat)
        cp, sp = math.cos(phi), math.sin(phi)
        ring_r = radius * cp
        n_lon = max(1, int(2.0 * math.pi * max(ring_r, step * 0.2) / step))
        thetas = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False, dtype=np.float32)
        nx = cp * np.cos(thetas)
        ny = np.full_like(thetas, sp)
        nz = cp * np.sin(thetas)
        n = np.stack([nx, ny, nz], axis=1)
        pts.append(c + radius * n)
        norms.append(n)
    return np.concatenate(pts, axis=0), np.concatenate(norms, axis=0)


def box_faces(size: Tuple[float, float, float], step: float) -> Tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = size
    faces = [
        ((-sx / 2, sy, -sz / 2), (sx, 0, 0), (0, 0, sz), (0, 1, 0)),
        ((sx / 2, 0, -sz / 2), (0, sy, 0), (0, 0, sz), (1, 0, 0)),
        ((-sx / 2, 0, -sz / 2), (0, sy, 0), (0, 0, sz), (-1, 0, 0)),
        ((-sx / 2, 0, sz / 2), (sx, 0, 0), (0, sy, 0), (0, 0, 1)),
        ((-sx / 2, 0, -sz / 2), (sx, 0, 0), (0, sy, 0), (0, 0, -1)),
    ]
    pts, nr = [], []
    for o, ua, ub, n in faces:
        o_a = np.array(o, dtype=np.float32)
        ua_a = np.array(ua, dtype=np.float32)
        ub_a = np.array(ub, dtype=np.float32)
        ns = max(2, int(np.linalg.norm(ua_a) / step) + 1)
        nt = max(2, int(np.linalg.norm(ub_a) / step) + 1)
        s, v = np.meshgrid(
            np.linspace(0.0, 1.0, ns, dtype=np.float32),
            np.linspace(0.0, 1.0, nt, dtype=np.float32),
        )
        p = o_a + s.reshape(-1, 1) * ua_a + v.reshape(-1, 1) * ub_a
        pts.append(p)
        nr.append(np.tile(np.array(n, dtype=np.float32), (ns * nt, 1)))
    return np.concatenate(pts, axis=0), np.concatenate(nr, axis=0)


# ---------------------------------------------------------------------------
# Point cloud container (matches the video's cloud.add(...) structure)
# ---------------------------------------------------------------------------
class PointCloud:
    def __init__(self) -> None:
        self._pos: List[np.ndarray] = []
        self._norm: List[np.ndarray] = []
        self._tag: List[np.ndarray] = []
        self._amb: List[np.ndarray] = []
        self._diff: List[np.ndarray] = []
        self._spec: List[np.ndarray] = []
        self._t0: List[np.ndarray] = []
        self._dur: List[np.ndarray] = []
        self._kind: List[np.ndarray] = []
        self._anchor: List[np.ndarray] = []
        self._seed: List[np.ndarray] = []

    def add(
        self,
        pos: np.ndarray,
        norm: np.ndarray,
        tag: int | np.ndarray,
        amb: float = 0.25,
        diff: float = 0.72,
        spec: float = 0.20,
        t0: float | np.ndarray = 0.0,
        dur: float = 0.6,
        kind: int = 0,
        anchor: np.ndarray | Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        n = len(pos)
        if n == 0:
            return
        self._pos.append(pos.astype(np.float32))
        self._norm.append(normalize_rows(norm.astype(np.float32)))
        if np.ndim(tag) == 0:
            self._tag.append(np.full(n, int(tag), dtype=np.int32))
        else:
            self._tag.append(np.asarray(tag, dtype=np.int32))
        self._amb.append(np.full(n, amb, dtype=np.float32))
        self._diff.append(np.full(n, diff, dtype=np.float32))
        self._spec.append(np.full(n, spec, dtype=np.float32))
        if np.ndim(t0) == 0:
            self._t0.append(np.full(n, float(t0), dtype=np.float32))
        else:
            self._t0.append(np.asarray(t0, dtype=np.float32))
        self._dur.append(np.full(n, dur, dtype=np.float32))
        self._kind.append(np.full(n, kind, dtype=np.int32))
        anc = np.asarray(anchor, dtype=np.float32)
        self._anchor.append(np.tile(anc, (n, 1)))
        self._seed.append(np.random.default_rng(1337 + len(self._seed)).random(n).astype(np.float32))

    def finalize(self) -> None:
        self.pos = np.concatenate(self._pos, axis=0)
        self.norm = np.concatenate(self._norm, axis=0)
        self.tag = np.concatenate(self._tag, axis=0)
        self.amb = np.concatenate(self._amb, axis=0)
        self.diff = np.concatenate(self._diff, axis=0)
        self.spec = np.concatenate(self._spec, axis=0)
        self.t0 = np.concatenate(self._t0, axis=0)
        self.dur = np.concatenate(self._dur, axis=0)
        self.kind = np.concatenate(self._kind, axis=0)
        self.anchor = np.concatenate(self._anchor, axis=0)
        self.seed = np.concatenate(self._seed, axis=0)
        # Clear staging lists
        self._pos.clear()
        self._norm.clear()
        self._tag.clear()
        self._amb.clear()
        self._diff.clear()
        self._spec.clear()
        self._t0.clear()
        self._dur.clear()
        self._kind.clear()
        self._anchor.clear()
        self._seed.clear()


# ---------------------------------------------------------------------------
# Tree radius profile (classic tiered evergreen silhouette)
# ---------------------------------------------------------------------------
def tree_radius(y: float, angle: float) -> float:
    """Return outer radius of the pine foliage at height y and azimuth angle."""
    y_bot = GROUND_Y + 0.14
    y_top = 1.62
    h = np.clip((y - y_bot) / (y_top - y_bot), 0.0, 1.0)
    # Tapered cone with soft fullness
    cone = 1.32 * ((1.0 - h) ** 0.92) + 0.03
    # Overlapping pine tiers (7 tiers)
    tier_phase = (h * 7.2) % 1.0
    tier_flare = 0.72 + 0.34 * (1.0 - tier_phase) ** 0.75
    # Subtle organic branch lobes around circumference
    lobe = 1.0 + 0.075 * math.sin(angle * 7.0 + h * 15.0) + 0.045 * math.cos(angle * 11.0 - h * 9.0)
    return float(max(0.03, cone * tier_flare * lobe))


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------
def build_snow_base(cloud: PointCloud) -> None:
    rng = np.random.default_rng(7)
    radii = np.arange(0.04, 2.08, 0.042, dtype=np.float32)
    pts = []
    norms = []
    t0s = []
    for r in radii:
        count = max(12, int(2.0 * math.pi * r / 0.042))
        ang = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False, dtype=np.float32)
        ang += rng.uniform(-0.015, 0.015, size=count).astype(np.float32)
        # Gentle mound higher toward center
        y = GROUND_Y + 0.048 * np.exp(-r * r * 0.60) + 0.012 * np.sin(ang * 5.0) * (r / 2.08)
        x = r * np.cos(ang)
        z = r * np.sin(ang)
        pts.append(np.stack([x, y, z], axis=1))
        nx = 0.08 * np.cos(ang)
        ny = np.ones_like(ang)
        nz = 0.08 * np.sin(ang)
        norms.append(np.stack([nx, ny, nz], axis=1))
        t0s.append(np.full(count, BASE_T0 + 0.45 * (r / 2.08), dtype=np.float32))
    # Smooth rounded rim skirt for thickness
    for rim_dy, rim_dr in ((0.0, 2.08), (-0.025, 2.07), (-0.05, 2.04)):
        rim_n = int(2.0 * math.pi * rim_dr / 0.042)
        ang = np.linspace(0.0, 2.0 * math.pi, rim_n, endpoint=False, dtype=np.float32)
        x = rim_dr * np.cos(ang)
        z = rim_dr * np.sin(ang)
        y = np.full_like(ang, GROUND_Y + rim_dy)
        pts.append(np.stack([x, y, z], axis=1))
        norms.append(np.stack([np.cos(ang), np.full_like(ang, 0.12), np.sin(ang)], axis=1))
        t0s.append(np.full(rim_n, BASE_T0 + 0.48, dtype=np.float32))

    cloud.add(
        np.concatenate(pts, axis=0),
        np.concatenate(norms, axis=0),
        MAT_SNOW,
        amb=0.45,
        diff=0.58,
        spec=0.25,
        t0=np.concatenate(t0s, axis=0),
        dur=BASE_DUR,
        kind=1,
        anchor=(0.0, GROUND_Y, 0.0),
    )


def build_trunk(cloud: PointCloud) -> None:
    pts = []
    norms = []
    ys = np.linspace(GROUND_Y, GROUND_Y + 0.42, 7, dtype=np.float32)
    for y in ys:
        r = 0.19
        n = 16
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float32)
        pts.append(np.stack([r * np.cos(ang), np.full_like(ang, y), r * np.sin(ang)], axis=1))
        norms.append(np.stack([np.cos(ang), np.zeros_like(ang), np.sin(ang)], axis=1))
    cloud.add(
        np.concatenate(pts, axis=0),
        np.concatenate(norms, axis=0),
        MAT_TRUNK,
        amb=0.22,
        diff=0.65,
        spec=0.05,
        t0=TREE_T0,
        dur=TREE_DUR * 0.65,
        kind=2,
        anchor=(0.0, GROUND_Y + 0.18, 0.0),
    )


def build_foliage(cloud: PointCloud) -> None:
    rng = np.random.default_rng(42)
    y_bot = GROUND_Y + 0.14
    y_top = 1.62
    n_rings = 82
    ys = np.linspace(y_bot, y_top, n_rings, dtype=np.float32)

    pts = []
    norms = []
    tags = []
    t0s = []

    for y in ys:
        h = (y - y_bot) / (y_top - y_bot)
        r_est = tree_radius(float(y), 0.0)
        circum = 2.0 * math.pi * r_est
        n_ang = max(16, int(circum / 0.048))
        angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False, dtype=np.float32)
        angs += rng.uniform(-0.03, 0.03, size=n_ang).astype(np.float32)

        for a in angs:
            r_outer = tree_radius(float(y), float(a))
            depth_layers = (1.0,) if r_outer < 0.25 else (1.0, 0.88)
            for layer in depth_layers:
                if layer < 1.0 and rng.random() > 0.55:
                    continue
                rr = r_outer * layer + rng.uniform(-0.016, 0.016)
                yy = float(y) + rng.uniform(-0.012, 0.012)
                x = rr * math.cos(float(a))
                z = rr * math.sin(float(a))
                pts.append([x, yy, z])
                jitter = rng.normal(0.0, 0.16, size=3)
                nx = math.cos(float(a)) * 0.92 + jitter[0]
                ny = 0.36 + jitter[1]
                nz = math.sin(float(a)) * 0.92 + jitter[2]
                norms.append([nx, ny, nz])
                tags.append(MAT_PINE if (layer == 1.0 and rng.random() > 0.26) else MAT_PINE_DARK)
                t0s.append(TREE_T0 + 0.35 * (1.0 - h) * rng.random() * 0.65)

    cloud.add(
        np.array(pts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(tags, dtype=np.int32),
        amb=0.22,
        diff=0.78,
        spec=0.24,
        t0=np.array(t0s, dtype=np.float32),
        dur=TREE_DUR,
        kind=2,
        anchor=(0.0, 0.18, 0.0),
    )


def build_star(cloud: PointCloud) -> None:
    center_y = 1.72
    outer_r = 0.26
    inner_r = 0.105
    thickness = 0.065

    verts_2d = []
    for k in range(10):
        ang = math.pi * 0.5 + k * (math.pi / 5.0)
        r = outer_r if k % 2 == 0 else inner_r
        verts_2d.append((r * math.cos(ang), r * math.sin(ang)))

    pts = []
    norms = []
    # Front and back faceted pyramid faces
    for side in (1.0, -1.0):
        apex = np.array([0.0, 0.0, side * thickness], dtype=np.float32)
        for k in range(10):
            a = np.array([verts_2d[k][0], verts_2d[k][1], 0.0], dtype=np.float32)
            b = np.array([verts_2d[(k + 1) % 10][0], verts_2d[(k + 1) % 10][1], 0.0], dtype=np.float32)
            n = np.cross(b - a, apex - a)
            if n[2] * side < 0:
                n = -n
            n = n / max(float(np.linalg.norm(n)), 1e-6)
            for u in np.linspace(0.0, 1.0, 9, dtype=np.float32):
                for v in np.linspace(0.0, 1.0 - u, max(2, int(9 * (1.0 - u))), dtype=np.float32):
                    w = 1.0 - u - v
                    p = u * apex + v * a + w * b
                    pts.append([p[0], p[1] + center_y, p[2]])
                    norms.append(n)

    cloud.add(
        np.array(pts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        MAT_STAR,
        amb=0.55,
        diff=0.55,
        spec=0.65,
        t0=STAR_T0,
        dur=STAR_DUR,
        kind=4,
        anchor=(0.0, center_y, 0.0),
    )


def build_garland(cloud: PointCloud) -> None:
    y_top = 1.44
    y_bot = GROUND_Y + 0.34
    turns = 4.6
    n_steps = 520
    pts = []
    norms = []
    t0s = []

    for i in range(n_steps):
        u = i / (n_steps - 1)
        y = y_top + (y_bot - y_top) * u
        ang = u * turns * 2.0 * math.pi + 0.4
        r = tree_radius(float(y), float(ang)) + 0.055
        # Soft droop between waves
        droop = 0.032 * math.sin(ang * 4.0)
        cx = r * math.cos(ang)
        cy = y + droop
        cz = r * math.sin(ang)

        out = np.array([math.cos(ang), 0.25, math.sin(ang)], dtype=np.float32)
        out /= float(np.linalg.norm(out))

        # Thick ribbon / rope cross-section
        for dy in (-0.040, -0.015, 0.015, 0.040):
            for dr in (0.01, 0.036):
                p = np.array([cx, cy + dy, cz], dtype=np.float32) + out * dr
                pts.append(p)
                n = out + np.array([0.0, dy * 6.0, 0.0], dtype=np.float32)
                norms.append(n)
                t0s.append(GARLAND_T0 + u * GARLAND_DUR)

    cloud.add(
        np.array(pts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        MAT_GARLAND,
        amb=0.52,
        diff=0.72,
        spec=0.45,
        t0=np.array(t0s, dtype=np.float32),
        dur=0.22,
        kind=1,
        anchor=(0.0, 0.0, 0.0),
    )


def build_gifts(cloud: PointCloud) -> None:
    # (deg, radius, (width, height, depth), yaw, box_mat, ribbon_mat, delay, y_offset)
    gifts = [
        # Outer ring: mix of wide rectangles, tall rectangles, and chunky cubes
        (12,  1.54, (0.44, 0.22, 0.28),  0.28, MAT_GIFT_RED,    MAT_RIBBON,     0.00, 0.0),   # wide flat rectangle
        (48,  1.58, (0.28, 0.28, 0.28), -0.32, MAT_GIFT_BLUE,   MAT_RIBBON,     0.22, 0.0),   # cube
        (82,  1.52, (0.24, 0.46, 0.24),  0.18, MAT_GIFT_PURPLE, MAT_ORN_SILVER, 0.44, 0.0),   # tall rectangular tower
        (118, 1.56, (0.42, 0.24, 0.30),  0.48, MAT_GIFT_GREEN,  MAT_RIBBON,     0.66, 0.0),   # wide rectangle
        (152, 1.60, (0.30, 0.30, 0.30), -0.20, MAT_GIFT_RED,    MAT_ORN_SILVER, 0.88, 0.0),   # cube
        (188, 1.54, (0.24, 0.42, 0.28),  0.34, MAT_GIFT_BLUE,   MAT_RIBBON,     1.10, 0.0),   # tall rectangle
        (224, 1.56, (0.46, 0.20, 0.26), -0.40, MAT_GIFT_PURPLE, MAT_RIBBON,     1.32, 0.0),   # wide flat rectangle
        (262, 1.52, (0.28, 0.28, 0.28),  0.14, MAT_GIFT_GREEN,  MAT_ORN_SILVER, 1.54, 0.0),   # cube
        (298, 1.58, (0.26, 0.40, 0.24), -0.28, MAT_GIFT_RED,    MAT_RIBBON,     1.76, 0.0),   # tall rectangle
        (334, 1.54, (0.38, 0.24, 0.32),  0.52, MAT_GIFT_BLUE,   MAT_ORN_SILVER, 1.98, 0.0),   # wide rectangle
        # Small stacked / nested accent cubes
        (12,  1.54, (0.20, 0.20, 0.20), -0.25, MAT_GIFT_GREEN,  MAT_RIBBON,     0.55, 0.22),  # stacked mini cube
        (224, 1.56, (0.22, 0.16, 0.22),  0.35, MAT_GIFT_RED,    MAT_RIBBON,     1.85, 0.20),  # stacked mini box
        # Small tucked front-edge cubes
        (30,  1.78, (0.18, 0.18, 0.18),  0.42, MAT_GIFT_PURPLE, MAT_RIBBON,     1.20, 0.0),
        (138, 1.78, (0.22, 0.15, 0.18), -0.35, MAT_GIFT_BLUE,   MAT_RIBBON,     1.60, 0.0),
        (280, 1.78, (0.19, 0.19, 0.19),  0.18, MAT_GIFT_GREEN,  MAT_RIBBON,     2.05, 0.0),
    ]
    for deg, rad, size, yaw, tag, rib_tag, delay, y_off in gifts:
        a = math.radians(deg)
        at = np.array([rad * math.cos(a), GROUND_Y + 0.035 + y_off, rad * math.sin(a)], dtype=np.float32)
        anchor = at + np.array([0.0, size[1] * 0.5, 0.0], dtype=np.float32)
        p, n = box_faces(size, 0.028)
        rib = ((np.abs(n[:, 0]) < 0.5) & (np.abs(p[:, 0]) < 0.034)) | (
            (np.abs(n[:, 2]) < 0.5) & (np.abs(p[:, 2]) < 0.034)
        )
        tags = np.where(rib, rib_tag, tag)
        cloud.add(
            rot_y(p, yaw) + at,
            rot_y(n, yaw),
            tags,
            amb=0.32,
            diff=0.72,
            spec=0.34,
            t0=GIFT_T0 + delay,
            dur=0.68,
            kind=4,
            anchor=anchor,
        )
        sy = size[1]
        bows = [
            sphere_points((-0.048, sy + 0.030, 0.0), 0.044, 0.028),
            sphere_points((0.048, sy + 0.030, 0.0), 0.044, 0.028),
            sphere_points((0.0, sy + 0.022, 0.0), 0.034, 0.026),
        ]
        bp = np.concatenate([b[0] for b in bows], axis=0)
        bn = np.concatenate([b[1] for b in bows], axis=0)
        cloud.add(
            rot_y(bp, yaw) + at,
            rot_y(bn, yaw),
            rib_tag,
            amb=0.48,
            diff=0.65,
            spec=0.58,
            t0=GIFT_T0 + delay + 0.14,
            dur=0.60,
            kind=4,
            anchor=anchor,
        )


def build_ornaments(cloud: PointCloud) -> None:
    colors = [MAT_ORN_RED, MAT_ORN_GOLD, MAT_ORN_BLUE, MAT_ORN_PINK, MAT_ORN_SILVER]
    rng = np.random.default_rng(2026)

    # Tiered rows from top to bottom so ornaments pop in cleanly with green showing between
    rows = [
        (1.24, 3, 0.095),
        (0.92, 4, 0.106),
        (0.58, 5, 0.114),
        (0.20, 6, 0.120),
        (-0.22, 6, 0.124),
        (-0.64, 7, 0.128),
    ]

    idx = 0
    for row_i, (y, count, rad) in enumerate(rows):
        base_ang = row_i * 0.62
        for j in range(count):
            ang = base_ang + j * (2.0 * math.pi / count) + float(rng.uniform(-0.10, 0.10))
            yy = y + float(rng.uniform(-0.06, 0.06))
            r_tree = tree_radius(yy, ang)
            rr = r_tree + rad * 0.78
            center = (rr * math.cos(ang), yy, rr * math.sin(ang))
            sp, sn = sphere_points(center, rad, 0.018)
            base_tag = colors[(idx + row_i) % len(colors)]

            # Decorative contrasting equatorial band + thin secondary rings
            dy = sp[:, 1] - yy
            band_tag = MAT_ORN_SILVER if base_tag in (MAT_ORN_GOLD, MAT_ORN_RED) else MAT_RIBBON
            if idx % 3 == 0:
                # Single crisp center stripe
                stripe = np.abs(dy) < rad * 0.18
            elif idx % 3 == 1:
                # Double thin festive rings
                stripe = (np.abs(np.abs(dy) - rad * 0.28) < rad * 0.10)
            else:
                # Vertical scalloped/ribbed accents + thin equator
                dx = sp[:, 0] - center[0]
                dz = sp[:, 2] - center[2]
                phi = np.arctan2(dz, dx)
                stripe = (np.abs(dy) < rad * 0.12) | (np.cos(phi * 4.0) > 0.88)

            tags = np.where(stripe, band_tag, base_tag)
            t0 = ORN_T0 + idx * ORN_STEP
            cloud.add(
                sp,
                sn,
                tags,
                amb=0.42,
                diff=0.66,
                spec=1.18,
                t0=t0,
                dur=ORN_DUR,
                kind=4,
                anchor=center,
            )

            # Metallic gold ornament crown / cap on top
            cap_center = (center[0], yy + rad * 0.96, center[2])
            cap_pts = []
            cap_n = []
            for cy_off in (0.0, rad * 0.12, rad * 0.24):
                cr = rad * (0.28 if cy_off < rad * 0.2 else 0.12)
                for k in range(10):
                    a = k * (2.0 * math.pi / 10.0)
                    cap_pts.append([cap_center[0] + cr * math.cos(a), cap_center[1] + cy_off, cap_center[2] + cr * math.sin(a)])
                    cap_n.append([math.cos(a), 0.45, math.sin(a)])
            cloud.add(
                np.array(cap_pts, dtype=np.float32),
                np.array(cap_n, dtype=np.float32),
                MAT_RIBBON,
                amb=0.58,
                diff=0.55,
                spec=0.95,
                t0=t0 + 0.04,
                dur=ORN_DUR,
                kind=4,
                anchor=center,
            )
            idx += 1


def build_fairy_lights(cloud: PointCloud) -> None:
    rng = np.random.default_rng(314)
    y_top = 1.46
    y_bot = GROUND_Y + 0.28
    n_lights = 72
    pts = []
    norms = []
    t0s = []
    for i in range(n_lights):
        u = i / (n_lights - 1)
        y = y_top + (y_bot - y_top) * u + float(rng.uniform(-0.04, 0.04))
        ang = u * 6.5 * 2.0 * math.pi + float(rng.uniform(-0.18, 0.18))
        r = tree_radius(y, ang) + 0.045
        p = np.array([r * math.cos(ang), y, r * math.sin(ang)], dtype=np.float32)
        n = np.array([math.cos(ang), 0.25, math.sin(ang)], dtype=np.float32)
        pts.append(p)
        norms.append(n)
        t0s.append(GARLAND_T0 + 0.4 + u * 2.4)
    cloud.add(
        np.array(pts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        MAT_LIGHT,
        amb=0.85,
        diff=0.35,
        spec=0.95,
        t0=np.array(t0s, dtype=np.float32),
        dur=0.35,
        kind=1,
        anchor=(0.0, 0.0, 0.0),
    )


def build_scene() -> PointCloud:
    cloud = PointCloud()
    build_snow_base(cloud)
    build_trunk(cloud)
    build_foliage(cloud)
    build_star(cloud)
    build_garland(cloud)
    build_fairy_lights(cloud)
    build_gifts(cloud)
    build_ornaments(cloud)
    cloud.finalize()
    return cloud


# ---------------------------------------------------------------------------
# Snowfield background
# ---------------------------------------------------------------------------
@dataclass
class SnowFlake:
    x: float
    y: float
    vy: float
    vx: float
    size: int
    bright: int


def make_snow(count: int = 165) -> List[SnowFlake]:
    rng = np.random.default_rng(99)
    flakes = []
    for i in range(count):
        near = i >= int(count * 0.65)
        flakes.append(
            SnowFlake(
                x=float(rng.uniform(0, WINDOW_W)),
                y=float(rng.uniform(0, WINDOW_H)),
                vy=float(rng.uniform(34, 64) if near else rng.uniform(14, 30)),
                vx=float(rng.uniform(-14, 14) if near else rng.uniform(-7, 7)),
                size=2 if near else 1,
                bright=int(rng.integers(190, 255) if near else rng.integers(110, 175)),
            )
        )
    return flakes


# ---------------------------------------------------------------------------
# Glyph cache for fast crisp ASCII rendering
# ---------------------------------------------------------------------------
class GlyphCache:
    def __init__(self, font: pygame.font.Font) -> None:
        self.font = font
        self.cache: dict[Tuple[int, int, int, int], pygame.Surface] = {}

    def get(self, ch_idx: int, r: int, g: int, b: int) -> pygame.Surface:
        # Quantize slightly to keep cache small and hit rate high
        qr = (r >> 4) << 4
        qg = (g >> 4) << 4
        qb = (b >> 4) << 4
        key = (ch_idx, qr, qg, qb)
        surf = self.cache.get(key)
        if surf is None:
            ch = ASCII_RAMP[ch_idx]
            fg = (min(255, qr + 12), min(255, qg + 12), min(255, qb + 12))
            # Soft colored background cell glow so ASCII strokes blend into vivid 3D forms
            bg = (int(fg[0] * 0.24), int(fg[1] * 0.24), int(fg[2] * 0.24))
            surf = pygame.Surface((CELL_W, CELL_H))
            surf.fill(bg)
            glyph = self.font.render(ch, True, fg)
            gx = (CELL_W - glyph.get_width()) // 2
            gy = (CELL_H - glyph.get_height()) // 2
            surf.blit(glyph, (gx, gy))
            self.cache[key] = surf
        return surf


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Christmas Tree")
    clock = pygame.time.Clock()

    # Crisp monospace font sized to cell height
    font_size = max(8, CELL_H + 1)
    font = pygame.font.SysFont("consolas", font_size, bold=True)
    glyphs = GlyphCache(font)

    cloud = build_scene()
    flakes = make_snow(130)

    # Lighting vectors
    key_dir = np.array([0.48, 0.56, 0.67], dtype=np.float32)
    key_dir /= float(np.linalg.norm(key_dir))
    fill_dir = np.array([-0.62, 0.20, 0.76], dtype=np.float32)
    fill_dir /= float(np.linalg.norm(fill_dir))
    view_dir = np.array([0.0, 0.14, 1.0], dtype=np.float32)
    view_dir /= float(np.linalg.norm(view_dir))
    half_vec = key_dir + view_dir
    half_vec /= float(np.linalg.norm(half_vec))

    # Camera pitch (subtle top-down angle to reveal snowy base & gift tops)
    pitch = 0.20
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_z = 5.15
    fov_x = GRID_W * 0.92
    fov_y = GRID_H * 1.12

    n_ramp = len(ASCII_RAMP) - 1
    sim_time = 0.0
    yaw = 0.0
    spin_speed = SPIN_SPEED
    paused = False
    running = True

    while running:
        dt = min(clock.tick(TARGET_FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim_time = 0.0
                elif event.key == pygame.K_LEFT:
                    spin_speed = max(-1.6, spin_speed - 0.12)
                elif event.key == pygame.K_RIGHT:
                    spin_speed = min(1.6, spin_speed + 0.12)

        if not paused:
            sim_time += dt
            yaw += spin_speed * dt
            if sim_time >= LOOP_DURATION:
                sim_time -= LOOP_DURATION
            for f in flakes:
                f.y += f.vy * dt
                f.x += f.vx * dt
                if f.y > WINDOW_H + 4:
                    f.y = -4.0
                if f.x < -4:
                    f.x += WINDOW_W + 8
                elif f.x > WINDOW_W + 4:
                    f.x -= WINDOW_W + 8

        # Quick fade out right before loop restart
        fade = 1.0
        if sim_time > LOOP_DURATION - 0.7:
            fade = max(0.0, (LOOP_DURATION - sim_time) / 0.7)

        screen.fill((0, 0, 0))

        # Background snow
        for f in flakes:
            c = int(f.bright * (0.35 + 0.65 * fade))
            if f.size == 1:
                screen.set_at((int(f.x), int(f.y)), (c, c, c))
            else:
                pygame.draw.rect(screen, (c, c, c), (int(f.x), int(f.y), 2, 2))

        # Compute per-point visibility & scale animation
        raw_p = (sim_time - cloud.t0) / cloud.dur
        vis_mask = raw_p > 0.0
        if not np.any(vis_mask):
            pygame.display.flip()
            continue

        p = np.clip(raw_p[vis_mask], 0.0, 1.0)
        kind = cloud.kind[vis_mask]

        # Scale per animation kind:
        # 1: smooth fade/scale (snow base, garland)
        # 2: tree grows up & out from compact glowing core
        # 4: bouncy pop-in around anchor (gifts, ornaments, star)
        scale = np.ones_like(p)
        k1 = kind == 1
        k2 = kind == 2
        k4 = kind == 4
        if np.any(k1):
            scale[k1] = ease_out_cubic(p[k1])
        if np.any(k2):
            scale[k2] = 0.22 + 0.78 * ease_out_cubic(p[k2])
        if np.any(k4):
            scale[k4] = np.maximum(0.0, ease_out_back(p[k4]))

        pos = cloud.pos[vis_mask]
        anc = cloud.anchor[vis_mask]
        norm = cloud.norm[vis_mask]
        tag = cloud.tag[vis_mask]
        amb = cloud.amb[vis_mask]
        diff = cloud.diff[vis_mask]
        spec = cloud.spec[vis_mask]
        seed = cloud.seed[vis_mask]

        # Apply anchor-relative scale
        world_p = anc + (pos - anc) * scale[:, None]

        # Rotate around Y axis
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = world_p[:, 0] * cy + world_p[:, 2] * sy
        ry = world_p[:, 1]
        rz = -world_p[:, 0] * sy + world_p[:, 2] * cy

        nx = norm[:, 0] * cy + norm[:, 2] * sy
        ny = norm[:, 1]
        nz = -norm[:, 0] * sy + norm[:, 2] * cy

        # Apply camera pitch around X axis
        py_cam = ry * cp - rz * sp
        pz_cam = ry * sp + rz * cp + cam_z

        n_y = ny * cp - nz * sp
        n_z = ny * sp + nz * cp
        n_x = nx

        # Keep points in front of camera
        front = pz_cam > 0.6
        if not np.any(front):
            pygame.display.flip()
            continue

        rx = rx[front]
        py_cam = py_cam[front]
        pz_cam = pz_cam[front]
        n_x = n_x[front]
        n_y = n_y[front]
        n_z = n_z[front]
        tag = tag[front]
        amb = amb[front]
        diff = diff[front]
        spec = spec[front]
        seed = seed[front]
        p_vis = p[front]

        # Project to ASCII grid
        inv_z = 1.0 / pz_cam
        gx = (GRID_W * 0.5 + rx * fov_x * inv_z).astype(np.int32)
        gy = (GRID_H * 0.5 - (py_cam - 0.14) * fov_y * inv_z).astype(np.int32)

        in_bounds = (gx >= 0) & (gx < GRID_W) & (gy >= 0) & (gy < GRID_H)
        if not np.any(in_bounds):
            pygame.display.flip()
            continue

        gx = gx[in_bounds]
        gy = gy[in_bounds]
        pz_cam = pz_cam[in_bounds]
        n_x = n_x[in_bounds]
        n_y = n_y[in_bounds]
        n_z = n_z[in_bounds]
        tag = tag[in_bounds]
        amb = amb[in_bounds]
        diff = diff[in_bounds]
        spec = spec[in_bounds]
        seed = seed[in_bounds]
        p_vis = p_vis[in_bounds]

        # Depth-sort back-to-front into a flat character grid
        flat = gy * GRID_W + gx
        order = np.argsort(pz_cam)[::-1]
        flat = flat[order]

        # Keep only the frontmost point per cell (last occurrence in back-to-front order)
        # Reversing allows np.unique to pick the closest point directly.
        flat_rev = flat[::-1]
        uniq_flat, first_idx = np.unique(flat_rev, return_index=True)
        pick = order[::-1][first_idx]

        cx = uniq_flat % GRID_W
        cy_grid = uniq_flat // GRID_W
        nx_p = n_x[pick]
        ny_p = n_y[pick]
        nz_p = n_z[pick]
        tag_p = tag[pick]
        amb_p = amb[pick]
        diff_p = diff[pick]
        spec_p = spec[pick]
        seed_p = seed[pick]
        pv = p_vis[pick]

        # Lambert + Blinn-Phong lighting (strong fill so both sides stay vivid)
        ndotl1 = np.maximum(0.0, nx_p * key_dir[0] + ny_p * key_dir[1] + nz_p * key_dir[2])
        ndotl2 = np.maximum(0.0, nx_p * fill_dir[0] + ny_p * fill_dir[1] + nz_p * fill_dir[2])
        ndoth = np.maximum(0.0, nx_p * half_vec[0] + ny_p * half_vec[1] + nz_p * half_vec[2])
        spec_term = spec_p * (ndoth ** 14.0)

        lum = (amb_p + 0.16) + diff_p * (0.72 * ndotl1 + 0.42 * ndotl2) + spec_term

        # Subtle twinkle on star, fairy lights, and pine needles
        twinkle = np.where(
            tag_p == MAT_STAR,
            0.18 * np.sin(sim_time * 9.0 + seed_p * 25.0),
            np.where(
                tag_p == MAT_LIGHT,
                0.35 * np.sin(sim_time * 5.2 + seed_p * 32.0),
                np.where(
                    (tag_p == MAT_PINE) & (seed_p > 0.90),
                    0.28 * np.maximum(0.0, np.sin(sim_time * 6.5 + seed_p * 60.0)),
                    0.0,
                ),
            ),
        )
        # Subtle arrival shimmer when an ornament/gift finishes popping in
        is_orn = (tag_p >= MAT_ORN_RED) & (tag_p <= MAT_ORN_SILVER)
        pop_flash = np.where(is_orn & (pv > 0.55) & (pv < 0.98), 0.28 * np.sin((pv - 0.55) / 0.43 * math.pi), 0.0)
        lum = np.clip((lum + twinkle + pop_flash) * np.minimum(1.0, pv * 2.5) * fade, 0.0, 1.45)

        # Pick ASCII character index & boosted RGB color
        ch_indices = np.clip((lum * 0.82 * n_ramp).astype(np.int32), 2, n_ramp)
        base_rgb = PALETTE[tag_p]

        # Mix specular highlight toward warm white
        bright = np.clip(0.38 + lum * 0.82, 0.0, 1.25)[:, None]
        white_mix = np.clip(spec_term * 0.80 + np.maximum(0.0, twinkle) * 1.1, 0.0, 0.78)[:, None]
        rgb = np.clip(base_rgb * bright * (1.0 - white_mix) + 255.0 * white_mix, 0, 255).astype(np.int32)

        # Blit all visible ASCII cells
        blit = screen.blit
        get_glyph = glyphs.get
        ox, oy = OFFSET_X, OFFSET_Y
        cw, ch = CELL_W, CELL_H

        for i in range(len(cx)):
            ci = int(ch_indices[i])
            r, g, b = int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2])
            surf = get_glyph(ci, r, g, b)
            blit(surf, (ox + int(cx[i]) * cw, oy + int(cy_grid[i]) * ch))

        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
