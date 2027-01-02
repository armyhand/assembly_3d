"""Two views of the same fitted opening, at full-board and local scales."""

import cv2
import numpy as np

from blind.geometry import BOARD, X_CUTS, Y_CUTS, bounds
from tools.movie_map import LEFT, TOP, WIDTH, mapxy
from tools.movie_paint import (
    BOLD,
    DEEP,
    INK,
    MINT,
    MONO,
    NUM,
    ORANGE,
    REGULAR,
    SHORT,
    SUB,
    TEAL,
    WHITE,
    WIRE,
    checkmark,
    line,
    text,
)
from tools.movie_timeline import CAT

BLUE = (42, 85, 158)
PALE = (208, 225, 241)
PALE_GREEN = (183, 228, 217)
LIGHT_ORANGE = (255, 239, 216)
NEUTRAL = (239, 244, 246)
MUTE = (117, 139, 147)


def fixed(xy):
    return np.rint(xy * 16).astype("i4")


def contact(a, xy, radius):
    center = fixed(xy)
    cv2.circle(a, center, int((radius + 1.35) * 16), WHITE, -1, cv2.LINE_AA, shift=4)
    cv2.circle(a, center, int(radius * 16), TEAL, -1, cv2.LINE_AA, shift=4)


def zoom(c, region, pending):
    """Show the raw sample positions. No nearest-contour snapping, even on a poor fit."""
    panel = np.full((430 if region.holes else 390, 306, 3), DEEP, "u1")
    title = SHORT[region.kind] if region.kind is not None else "形状待定"
    text(panel, f"{c + 1} 区    {title}", 16, 25, 22, WHITE, BOLD)
    state = "已留置" if region.locked else "配准中" if pending else "匹配通过" if region.ready else "待补证"
    text(
        panel, state, 290, 25, 19, MINT if region.ready and not pending else (255, 196, 139), BOLD, "right"
    )
    panel[51:257, 9:297] = (247, 250, 251)
    if region.holes:
        union = np.concatenate([*region.holes, *region.pins, region.points])
    else:
        union = np.vstack([bounds(c), region.points])
    center = 0.5 * (union.min(0) + union.max(0))
    # One common viewport, including the points and all shafts.
    px = min(np.array([258, 181]) / np.maximum(np.ptp(union, axis=0), 1.0))

    def local_xy(q):
        return (q - center) * [px, -px] + [153, 154]

    for h in region.pins:
        cv2.fillPoly(panel, [fixed(local_xy(h))], PALE, cv2.LINE_AA, shift=4)
    for h in region.holes:
        cv2.polylines(panel, [fixed(local_xy(h))], True, BLUE, 2, cv2.LINE_AA, shift=4)
    if len(region.holes) > 1 and not pending:
        # These are inlier counts per opening in the current fit. A measured
        # point outside the support band stays visible but is not a vote.
        for h, count in zip(region.holes, region.support, strict=True):
            x, y = local_xy(0.5 * (h.min(0) + h.max(0)))
            if np.min(np.linalg.norm(local_xy(region.points) - [x, y], axis=1)) > 25:
                text(panel, f"{count} 点", x, y, 18, TEAL if count >= 2 else ORANGE, BOLD, "center")
    for q in local_xy(region.points):
        contact(panel, q, 4.4)
    if region.holes:
        panel[270:282, 17:30] = PALE
        text(panel, "插销截面", 38, 276, 17, WHITE)
        line(panel, 122, 276, 140, 276, (111, 170, 253), 3)
        text(panel, "拟合孔缘", 147, 276, 17, WHITE)
        cv2.circle(panel, (236, 276), 5, MINT, -1, cv2.LINE_AA)
        text(panel, "触点", 249, 276, 17, WHITE)
    else:
        text(panel, f"已记录 {len(region.points)} 个触点", 153, 276, 19, MINT, BOLD, "center")
    line(panel, 16, 297, 290, 297, (69, 104, 119))
    if region.kind is None:
        detail = "至少三个点才配准" if len(region.points) < 3 else "暂无可分配的候选"
        text(panel, detail, 153, 327, 22, WHITE, BOLD, "center")
        text(panel, "保留原始点位，等待补探", 153, 364, 18, (183, 211, 221), REGULAR, "center")
    elif pending:
        text(panel, "按拟合姿态叠合孔缘与触点", 153, 357, 20, WHITE, BOLD, "center")
    else:
        for j, label in enumerate(("拟合分", "分配分", "匹配分")):
            cx = 55 + 98 * j
            color = MINT if j == 2 else WHITE
            text(panel, label, cx, 317, 17, color, REGULAR, "center")
            text(panel, f"{region.scores[j]:.1f}", cx, 344, 22, color, NUM, "center")
        text(panel, f"{len(region.points)} 个触点", 17, 374, 17, (191, 216, 227))
        text(panel, f"残差 P85   {region.q85:.3f} mm", 289, 374, 17, (191, 216, 227), REGULAR, "right")
        line(panel, 16, 392, 290, 392, (69, 104, 119))
        counts = " / ".join(map(str, region.support))
        text(panel, f"轴支持  {counts}", 17, 410, 17, WHITE)
        color = MINT if region.ready else (255, 196, 139)
        text(panel, region.status, 289, 410, 17, color, BOLD, "right")
    return panel


def locate(c, region):
    """Prefer the top-left corner, moving the label only to avoid occlusion."""
    lo, hi = mapxy(bounds(c))
    x0, y1 = lo
    x1, y0 = hi
    corners = np.array([[x0 + 13, y0 + 13], [x1 - 13, y0 + 13], [x0 + 13, y1 - 13], [x1 - 13, y1 - 13]])
    cloud = [region.points]
    for path in region.holes:
        v = np.linspace(0.0, 1.0, 18, endpoint=False)[:, None, None]
        cloud.append((path + v * (np.roll(path, -1, axis=0) - path)).reshape(-1, 2))
    p = mapxy(np.vstack(cloud))
    if len(p):
        clearance = np.linalg.norm(p[:, None, :] - corners, axis=-1).min(0)
        corners = corners[np.argsort(-np.minimum(clearance, 21.0), kind="stable")]
    return tuple(np.rint(corners[0]).astype(int))


def overview(a, snap, pending, spot, closed):
    a[510:962, 1308:] = WHITE
    text(a, "触觉地图", 1327, 540, 26, INK, BOLD)
    line(a, 1453, 528, 1453, 551, WIRE, 2)
    kept = sum(len(r.points) for r in snap.cells)
    done = sum(r.locked for r in snap.cells)
    for x, tag, num, shade in (
        (1475, "探测", f"{closed:03d}", INK),
        (1621, "入图", f"{kept:02d}", TEAL),
        (1767, "留置", f"{done}/9", TEAL),
    ):
        text(a, tag, x, 541, 20, SUB)
        text(a, num, x + 55, 540, 25, shade, NUM)
    for c, r in enumerate(snap.cells):
        p, q = np.rint(mapxy(bounds(c))).astype(int)
        shade = LIGHT_ORANGE if spot == c else (227, 244, 239) if r.locked else NEUTRAL
        cv2.rectangle(a, (p[0] + 1, q[1] + 1), (q[0] - 1, p[1] - 1), shade, -1)
    for v in X_CUTS:
        x = round(mapxy([v, 0])[0])
        line(a, x, TOP, x, TOP + WIDTH, WIRE)
    for v in Y_CUTS:
        y = round(mapxy([0, v])[1])
        line(a, LEFT, y, LEFT + WIDTH, y, WIRE)
    # Every dot and its corresponding profile uses exactly the same mapxy.
    # The station bounds above are used only for the cell ID and background.
    for c, r in enumerate(snap.cells):
        for h in r.holes:
            path = fixed(mapxy(h))
            cv2.fillPoly(a, [path], PALE_GREEN if r.locked else PALE, cv2.LINE_AA, shift=4)
            cv2.polylines(a, [path], True, BLUE, 2, cv2.LINE_AA, shift=4)
        x, y = locate(c, r)
        text(a, str(c + 1), x, y, 17, ORANGE if c == spot else SUB, NUM, "center")
    for r in snap.cells:
        for xy in mapxy(r.points):
            contact(a, xy, 3.15)
    for x, tag, align in [
        (1693, "区", "center"),
        (1727, "候选孔型", "left"),
        (1821, "点", "center"),
        (1902, "匹配分", "right"),
    ]:
        text(a, tag, x, 585, 17, SUB, BOLD, align)
    line(a, 1681, 602, 1903, 602, WIRE)
    for c, r in enumerate(snap.cells):
        y = 619 + 34 * c
        if c == spot:
            a[y - 16 : y + 17, 1678:1908] = LIGHT_ORANGE
        elif c % 2:
            a[y - 16 : y + 17, 1678:1908] = (246, 249, 250)
        color = ORANGE if c == spot else TEAL if r.locked else INK
        text(a, str(c + 1), 1693, y, 18, color, NUM, "center")
        if r.locked:
            checkmark(a, 1712, y, TEAL)
        elif r.ready and not pending[c]:
            cv2.circle(a, (1712, y), 5, BLUE, -1, cv2.LINE_AA)
        text(
            a,
            SHORT[r.kind] if r.kind is not None else "待定",
            1727,
            y,
            18,
            color if r.kind is not None else MUTE,
            BOLD if r.locked or c == spot else REGULAR,
        )
        text(a, str(len(r.points)), 1821, y, 17, SUB, MONO, "center")
        if pending[c] or r.kind is None:
            text(a, "…" if pending[c] else "—", 1875, y, 19, MUTE, REGULAR, "center")
        else:
            value = r.scores[2]
            text(a, f"{value:.1f}", 1902, y, 19, color if r.locked else BLUE, NUM, "right")
    cv2.circle(a, (1334, 937), 5, TEAL, -1, cv2.LINE_AA)
    text(a, "入图点", 1346, 937, 17, SUB)
    line(a, 1412, 937, 1431, 937, BLUE, 3)
    text(a, "拟合孔缘", 1438, 937, 17, SUB)
    cv2.arrowedLine(a, (1522, 942), (1539, 932), ORANGE, 2, cv2.LINE_AA, tipLength=0.4)
    text(a, "探测方向", 1547, 937, 17, SUB)
    cv2.circle(a, (1664, 937), 5, BLUE, -1, cv2.LINE_AA)
    text(a, "匹配通过", 1677, 937, 17, SUB)
    checkmark(a, 1792, 937, TEAL)
    text(a, "已留置", 1808, 937, 17, SUB)


class MapPanel:
    def __init__(self, history):
        self.history = history
        self.key = self.zoom_key = None

    def paint(self, a, r, i):
        snap, pending = self.history.at(i)
        stage = r.phase[i]
        spot = int(r.cell[i])
        show = bool(
            snap.step
            and (
                (stage == "DESIGN_WAIT" and snap.cause == "probe")
                or i == snap.src
                or r.role[i] == "assembly"
            )
        )
        if show:
            spot = snap.focus
        key = (snap.src, spot, pending)
        if key != self.key:
            overview(a, snap, pending, spot, int(r.closed_probes[i]))
            self.image = a[510:962, 1308:].copy()
            self.key = key
        else:
            a[510:962, 1308:] = self.image
        if show and spot >= 0:
            region = snap.cells[spot]
            if len(region.points):
                key = (snap.src, spot, pending[spot])
                if key != self.zoom_key:
                    self.inset = zoom(spot, region, pending[spot])
                    self.zoom_key = key
                a[160 : 160 + len(self.inset), 24:330] = self.inset
        n = int(r.commits[i])
        if n and i - r.added[n - 1][0] < 110:
            xy = mapxy(r.added[n - 1][1])
            cv2.circle(a, fixed(xy), 7 * 16, TEAL, 1, cv2.LINE_AA, shift=4)
        if (
            spot < 0
            or stage not in ("N1", "ENTRY_SEARCH", "N3", "N4", "UNLOAD", "REFRESH")
            or i >= len(r.force)
            or not np.isfinite(r.measured[i]).all()
        ):
            return
        # The arrow is the measured position of the selected probing feature.
        # It is not a rim contact. Its direction is the commanded search ray.
        rim = CAT[r.kind[i]].rim
        tip = r.measured[i] + r.rotation[i] @ rim[r.contact_zone[i]]
        x, y = np.rint(mapxy(tip[:2] - BOARD[:2])).astype(int)
        d = r.direction[i] * [1, -1]
        if LEFT <= x <= LEFT + WIDTH and TOP <= y <= TOP + WIDTH:
            cv2.circle(a, (x, y), 6, WHITE, -1, cv2.LINE_AA)
            cv2.circle(a, (x, y), 4, ORANGE, -1, cv2.LINE_AA)
            if abs(d).sum() > 0.2:
                end = tuple(
                    np.clip(
                        np.rint(d * 22 + [x, y]).astype(int),
                        [LEFT - 9, TOP - 8],
                        [LEFT + WIDTH + 8, TOP + WIDTH + 8],
                    )
                )
                cv2.arrowedLine(a, (x, y), end, ORANGE, 2, cv2.LINE_AA, tipLength=0.37)
