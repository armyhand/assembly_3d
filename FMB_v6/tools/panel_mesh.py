"""Conforming re-triangulation of the *same* board surface, physics side only.

The cap boundary comes exclusively from singly-owned edges of the original
CAD top triangle soup. Subdivide long edges without moving any corner. Fill
the material between the twelve rings using a Delaunay mesh restricted by
recovered edge segments. Close its side walls and verify the full volume,
orientation and topology. Changes neither driver readings nor catalogues.
"""

import hashlib

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from blind.geometry import ASSETS
from tools.geometry_fixture import check_edges, modified_board, normals, volume

MODEL = "conforming_panel_v1"
PITCH = 2.25


def boundary(tri):
    z = tri[:, :, 2]
    if not np.array_equal(np.unique(z), [-20.0, 0.0]):
        raise ValueError("requires an extruded board with a level top")
    cap = tri[(z == 0.0).all(1), :, :2]
    v, i = np.unique(cap.reshape(-1, 2), axis=0, return_inverse=True)
    t = i.reshape(-1, 3)
    directed = np.stack((t, np.roll(t, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, j, n = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True, return_index=True)
    e = directed[j[n == 1]]
    if (
        len(e) != 841
        or len(np.unique(e[:, 0])) != len(e)
        or not np.array_equal(np.sort(e[:, 0]), np.sort(e[:, 1]))
    ):
        raise ValueError("unexpected cap topology")
    return cap, v[e]


def split_edges(edges, counts):
    seq = []
    for (a, b), m in zip(edges, counts):
        points = a + np.arange(m)[:, None] * (b - a) / m
        seq.append(np.stack((points, np.vstack([points[1:], b])), axis=1))
    return np.concatenate(seq)


def interior(samples, boundary_edges):
    """Odd crossing rule on all loops at once, independently of their winding."""
    x, y = samples.T
    mask = np.zeros(len(y), bool)
    for a, b in boundary_edges:
        if a[1] == b[1]:
            continue
        which = np.flatnonzero((a[1] > y) != (b[1] > y))
        if len(which):
            mask[which] ^= x[which] < a[0] + (b[0] - a[0]) * (y[which] - a[1]) / (b[1] - a[1])
    return mask


def triangles(edges, spacing):
    spans = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    segments = split_edges(edges, np.ceil(spans / spacing).astype(int))
    lo = edges[:, 0].min(0)
    hi = edges[:, 0].max(0)
    x = np.arange(lo[0] + 0.5 * spacing, hi[0], spacing)
    y = np.arange(lo[1] + 0.5 * spacing, hi[1], spacing * np.sqrt(0.75))
    grid = np.stack(np.meshgrid(x, y), axis=-1)
    grid[::2, :, 0] += 0.5 * spacing
    grid = grid.reshape(-1, 2)
    grid = grid[interior(grid, edges)]
    grid = grid[cKDTree(segments[:, 0]).query(grid)[0] > 0.68 * spacing]
    # Delaunay edges recover the input PLC. Only missing segments are halved;
    # no unconstrained triangle may bridge a hole edge.
    for _ in range(12):
        p, i = np.unique(segments.reshape(-1, 2), axis=0, return_inverse=True)
        idx = i.reshape(-1, 2)
        v = np.vstack((p, grid))
        if len(v) != len(np.unique(v, axis=0)):
            raise ValueError("duplicate mesh vertex")
        t = Delaunay(v).simplices
        code = np.minimum(t, np.roll(t, 1, 1)) * len(v) + np.maximum(t, np.roll(t, 1, 1))
        missing = ~np.isin(idx.min(1) * len(v) + idx.max(1), code)
        if not missing.any():
            break
        segments = split_edges(segments, 1 + missing.astype(int))
    else:
        raise ValueError("could not recover board boundary")
    use = t[interior(v[t].mean(axis=1), edges)]
    if len(np.unique(use)) != len(v):
        raise ValueError("missing support vertex")
    cap = v[use]
    if not np.all(np.linalg.det(cap[:, :2] - cap[:, 2:]) > 0):
        raise ValueError("inverted top triangles")
    return cap, segments


def quality(cap):
    edges = np.linalg.norm(cap - np.roll(cap, 1, axis=1), axis=2)
    altitude = abs(np.linalg.det(cap[:, :2] - cap[:, 2:])) / edges.max(1)
    return dict(
        n=len(cap),
        min_altitude_mm=altitude.min(),
        p05_altitude_mm=np.quantile(altitude, 0.05),
        max_edge_mm=edges.max(),
        aspect_max=(edges.max(1) / altitude).max(),
    )


def remesh(original, spacing=PITCH):
    top, edges = boundary(original)
    cap, segments = triangles(edges, spacing)
    upper = np.pad(cap, ((0, 0), (0, 0), (0, 1)))
    lower = upper[:, ::-1] - [0.0, 0.0, 20.0]
    side = np.pad(segments, ((0, 0), (0, 0), (0, 1)))
    walls = []
    levels = np.linspace(0.0, -20.0, 1 + int(np.ceil(20.0 / spacing)))
    for a, b in zip(levels, levels[1:]):
        # Tangent a->b along the top boundary, solid on the left. Facing
        # outside, reverse the top edge of each two-triangle side strip.
        A = side + [0.0, 0.0, a]
        B = side + [0.0, 0.0, b]
        walls.append(np.stack((A[:, 1], A[:, 0], B[:, 0]), axis=1))
        walls.append(np.stack((A[:, 1], B[:, 0], B[:, 1]), axis=1))
    tri = np.ascontiguousarray(np.concatenate([upper, lower, *walls]))
    verts, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    pairs = check_edges(inv.ravel())
    diff = volume(tri) - volume(original)
    if (
        len(verts) - len(pairs) + len(tri) != 2 - 2 * 12
        or abs(diff) > 1.0e-6
        or np.min(np.linalg.norm(normals(tri), axis=1)) < 1e-4
    ):
        raise ValueError("repartition changed volume, Euler characteristic or orientation")
    info = dict(
        model=MODEL,
        pitch_mm=spacing,
        original=quality(top),
        revised=quality(cap),
        volume_change_mm3=diff,
        all_triangles=len(tri),
        boundary_segments=len(segments),
        vertex_count=len(verts),
        connections=len(pairs),
        sha256=hashlib.sha256(tri.tobytes()).hexdigest(),
    )
    return tri, info


def surface(spec=None):
    if spec and spec["opening_scale"] != 1.0:
        original = modified_board(spec)[0]
    else:
        with np.load(ASSETS / "plant.npz", allow_pickle=False) as d:
            original = d["board"]
    return remesh(original)


def configure(spec=None, model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("unrecognized board mesh")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        tri, check = surface(spec)
        m = scene.Geo.Mesh.Get(stage, "/World/FMB_small/resinBoard")
        pts, faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
        m.GetPointsAttr().Set(scene.Vt.Vec3fArray.FromNumpy((pts * 0.001).astype(np.float32)))
        m.GetFaceVertexCountsAttr().Set(scene.Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
        m.GetFaceVertexIndicesAttr().Set(scene.Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        print("PANEL", check, flush=True)
        return stage, q, info

    plant.build = build
