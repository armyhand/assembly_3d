"""Convert the pinned v6 STL assets once. Needs Shapely >= 2.1, SciPy, NumPy.
Does not execute during control. No global target poses are exported in catalogue.npz.
"""

import json
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon

from blind.geometry import ASSETS, ROOT, rz

from .fmb_small_v6 import face_contours, load_fmb_small


def moments(tris, rho):
    # Signed tetrahedra (origin,a,b,c). Density in kg/m^3, input vertices in mm.
    a, b, c = tris.transpose(1, 0, 2)
    vol = np.sum(a * np.cross(b, c), axis=1) / 6.0
    if vol.sum() < 0:
        vol = -vol
    total = vol.sum()
    r = a + b + c
    com = (vol @ r) / (4 * total)
    e2 = (sum((u.T * vol) @ u for u in (a, b, c, r))) / (20 * total)
    cov = e2 - np.outer(com, com)
    mass = total * rho * 1e-9
    inertia = (np.trace(cov) * np.eye(3) - cov) * mass * 1e-6
    assert mass > 0 and np.linalg.eigvalsh(inertia).min() > 0
    return mass, com, inertia


def split_hull(q, limit=20):
    # Most PhysX cooks simplify hulls with more than 64 vertices. Partition
    # the convex polygon on an existing diagonal without changing its outline.
    if len(q) <= limit:
        yield q
        return
    mid = len(q) // 2
    # Choose a dividing chord that keeps both children compact.
    diam = np.linalg.norm(q[:, None] - q[None, :], axis=2)

    def cost(i):
        d = np.roll(diam, (-i, -i), axis=(0, 1))
        r = np.r_[0, mid : len(q)]
        left = d[: mid + 1, : mid + 1].max()
        right = d[r][:, r].max()
        return max(left, right) + 0.32 * (left + right)

    longest = min(range(len(q)), key=cost)
    v = np.roll(q, -longest, axis=0)
    yield from split_hull(v[: mid + 1], limit)
    yield from split_hull(np.vstack([v[mid:], v[:1]]), limit)


def convex_pieces(loop):
    p = Polygon(loop)
    assert p.is_valid
    if p.convex_hull.area - p.area < 1e-5:
        yield from split_hull(np.asarray(p.convex_hull.exterior.coords[:-1]))
        return
    pieces = list(shapely.constrained_delaunay_triangles(p).geoms)
    # Only merge neighbours whose union is convex. Keeps AO slot, L corner and star valleys.
    while True:
        candidates = []
        for i, a in enumerate(pieces):
            for j in np.nonzero(shapely.intersects(pieces[:i], a))[0]:
                b = pieces[j]
                m = a.union(b)
                if isinstance(m, Polygon) and m.convex_hull.area - m.area < 1e-6:
                    candidates.append((a.intersection(b).length, i, int(j), m.convex_hull))
        if not candidates:
            break
        _, i, j, m = max(candidates)
        pieces[j] = m
        pieces.pop(i)
    assert shapely.union_all(pieces).symmetric_difference(p).area < 1e-4
    for a in pieces:
        yield from split_hull(np.asarray(a.exterior.coords[:-1]))


def prism(loop, z0, z1):
    # Return hull triangles. PhysX will cook each part separately.
    p = np.column_stack((np.tile(loop, (2, 1)), np.repeat([z0, z1], len(loop))))
    hull = ConvexHull(p)
    f = p[hull.simplices]
    mask = np.sum(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]) * hull.equations[:, :3], axis=1) < 0
    f[mask] = f[mask, ::-1]
    return f


def robot():
    model = ASSETS / "iiwa14"
    macro = next(iter(ET.parse(model / "iiwa14_description.xacro").getroot()))

    def values(node, key="xyz"):
        return list(map(float, node.get(key).split()))

    links = []
    for link in macro.findall("link")[:8]:
        inertia = link.find("inertial/inertia")
        m = [[float(inertia.get("i" + "".join(sorted((a, b))))) for a in "xyz"] for b in "xyz"]
        links.append(
            dict(
                com=values(link.find("inertial/origin")),
                mass=float(link.find("inertial/mass").get("value")),
                inertia=m,
                mesh_shift=values(link.find("collision/origin")),
            )
        )
    joints = [
        dict(offset=values(j.find("origin")), axis=values(j.find("axis")))
        for j in macro.findall("joint")[:7]
    ]
    (model / "model.json").write_text(json.dumps(dict(links=links, joints=joints), indent=2))


def main():
    folder = ASSETS / "fmb_small"
    rho = json.loads((ROOT / "configs/resin.json").read_text())["density_kg_m3"]
    targets, pg, b = load_fmb_small(folder, folder / "peg_board_small.stl")
    assert len(targets) == 9 and sum(len(t["holes"]) for t in targets) == 12
    public = {}
    plant = dict(board=b["triangles"], board_mass=moments(b["triangles"], rho)[0])
    manifest = {
        "sha256": dict(pg["hashes"], peg_board_small=b["sha256"]),
        "size_mm": [b["width"], b["height"], b["thickness"]],
        "static_triangles": len(b["triangles"]),
        "sealed_auxiliary_count": len(b["auxiliary_holes"]),
        "parts": [],
    }
    for k, t in enumerate(sorted(targets, key=lambda t: t["source_name"].lower())):
        ang = np.deg2rad(t["source_yaw_deg"])
        raw = t["source_tool"] - t["source_origin"]
        top = face_contours(raw, 55.0)[0]
        long_y = np.ptp(top[:, 1]) > np.ptp(top[:, 0])
        to_source = rz(np.pi / 2 if long_y else 0.0)
        to_board = rz(ang) @ to_source
        h = np.r_[top.mean(axis=0) @ to_source[:2, :2], 40.0]
        tris = raw @ to_source - h
        mass, com, inertia = moments(tris, rho)
        tips = [v @ to_board[:2, :2] for v in t["tips"]]
        holes = [v @ to_board[:2, :2] for v in t["holes"]]
        shoulder = max(face_contours(tris, -15.0), key=lambda a: Polygon(a).area)

        def pub(n, a):
            public[f"{k}_{n}"] = a

        def priv(n, a):
            plant[f"{k}_{n}"] = a

        pub("stem", t["source_name"][4:-8])
        pub("name", t["name"])
        pub("order", t["order"])
        pub("depth", t["depth"])
        pub("mass", mass)
        pub("h", h)
        pub("com", com)
        pub("gap", min(t["gaps"]))
        pub("n", len(holes))
        pub("shoulder", shoulder)
        pub("vertices", np.unique(tris.reshape(-1, 3).round(8), axis=0))
        parts = []
        for i, (tip, hole) in enumerate(zip(tips, holes)):
            pub(f"tip_{i}", tip)
            pub(f"hole_{i}", hole)
            parts.extend(prism(u, -40.0, -20.0) for u in convex_pieces(tip - h[:2]))
        if t["source_name"] == "peg_trible-pin.stl":
            # The long diagonal and the fillets make this convex plate prone
            # to losing vertices during hull simplification. Keep each edge.
            q = np.asarray(Polygon(shoulder).convex_hull.exterior.coords[:-1])
            assert abs(Polygon(q).area - Polygon(shoulder).area) < 1.0e-4
            parts.extend(
                prism(np.vstack([q.mean(0), a, b]), -20.0, -15.0) for a, b in zip(q, np.roll(q, -1, axis=0))
            )
        else:
            parts.extend(prism(u, -20.0, -15.0) for u in convex_pieces(shoulder))
        handle = top @ to_source[:2, :2] - h[:2]
        assert np.allclose(np.ptp(handle, axis=0), [30.0, 12.0], atol=0.01)
        parts.append(prism(handle, -15.0, 15.0))
        error = sum(moments(p, rho)[0] for p in parts) / mass - 1
        assert abs(error) < 1e-4, (k, error)
        priv("mesh", tris)
        priv("inertia", inertia)
        priv("count", len(parts))
        for i, v in enumerate(parts):
            priv(f"convex_{i}", v)
        priv("centre", t["board_center"])
        priv("rotation", to_board)
        priv("cell", t["kind"])
        manifest["parts"].append(
            dict(
                slot=k,
                filename=t["source_name"],
                mass_g=mass * 1000,
                convex_count=len(parts),
                relative_volume_error=error,
                gap_mm=min(t["gaps"]),
            )
        )
    np.savez_compressed(ASSETS / "catalogue.npz", **public)
    np.savez_compressed(ASSETS / "plant.npz", **plant)
    (ASSETS / "audit.json").write_text(json.dumps(manifest, indent=2))
    robot()
    print(json.dumps(manifest["parts"], indent=1))


if __name__ == "__main__":
    main()
