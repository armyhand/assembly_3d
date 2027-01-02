"""Bilingual instrument graphics for the continuous horizontal FMB replay."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import ImageFont

from blind.geometry import BOARD, bounds
from tools.movie_timeline import CAT, PHASES, SEQUENCE, check
from tools.optical_tape import blocks
from tools.replay_scene import Scene

W, H = 1920, 1080
PAPER = (247, 249, 248)
INK = (15, 36, 49)
SUB = (73, 99, 110)
TEAL = (0, 120, 111)
MINT = (108, 229, 199)
WARM = (244, 142, 58)
DEEP = (25, 51, 65)
WHITE = (255, 255, 255)
WIRE = (207, 220, 224)
ORANGE = (188, 76, 9)
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
NUM = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SHORT = ("AO 异形", "方圆双轴", "六边形", "L 形", "椭圆", "五边形", "圆角矩形", "五角星", "三圆轴")


@lru_cache(maxsize=80)
def font(size, path):
    return ImageFont.truetype(path, size=size, index=2 if path.endswith(".ttc") else 0)


@lru_cache(maxsize=4096)
def raster(text, size, path):
    f = font(size, path)
    tile = f.getmask(text, mode="L")
    w, h = tile.size
    a = np.asarray(tile, dtype="u1").reshape(h, w)
    return a[:, :, None].astype("f4") / 255.0


def text(a, word, x, cy, size=24, col=INK, face=REGULAR, align="left"):
    if not str(word):
        return 0
    mask = raster(str(word), size, face)
    h, w = mask.shape[:2]
    x = int(x - (w if align == "right" else w / 2 if align == "center" else 0))
    y = round(cy - h / 2)
    if x < 0 or y < 0 or x + w > a.shape[1] or y + h > a.shape[0]:
        raise ValueError(f"outside {word} {x} {y} {w} {h}")
    region = a[y : y + h, x : x + w]
    region[:] = (1.0 - mask) * region + mask * np.asarray(col, np.float32)
    return w


def digits(a, s, x, y, size, col=INK, face=MONO):
    # Constant baseline for rapidly changing timecodes.
    width = raster("0", size, face).shape[1]
    for i, k in enumerate(s):
        text(a, k, x + i * width, y + (int(size * 0.3) if k == "." else 0), size, col, face)


def clock(t):
    n = int(t * 10 + 0.00001)
    return f"{n // 36000:02d}:{n // 600 % 60:02d}:{n // 10 % 60:02d}.{n % 10}"


def line(a, x, y, x1, y1, c, w=1):
    cv2.line(a, (int(x), int(y)), (int(x1), int(y1)), c, w, cv2.LINE_AA)


def symbol(a, k, x, y, size, c):
    p = np.concatenate(CAT[k].tips)
    mid = 0.5 * (p.min(0) + p.max(0))
    scale = size / np.ptp(p, axis=0).max()
    for q in CAT[k].tips:
        xy = np.rint(((q - mid) * [scale, -scale] + [x, y]) * 16.0).astype("i4")
        cv2.fillPoly(a, [xy], c, cv2.LINE_AA, shift=4)


def checkmark(a, x, y, col):
    line(a, x - 6, y, x - 1, y + 5, col, 3)
    line(a, x - 1, y + 5, x + 8, y - 5, col, 3)


def mapxy(p):
    return np.rint([1343, 922] + np.asarray(p) * [2.08, -2.08]).astype(int)


def grid(a, r, i):
    spot = int(r.cell[i])
    n = int(r.commits[i])
    complete = int(r.completed[i])
    placed = {int(c): k for _, c, k in r.seats[:complete]}
    for c in range(9):
        p, q = mapxy(bounds(c))
        mid = (p + q) // 2
        color = (220, 241, 236) if c in placed else (255, 236, 214) if c == spot else (240, 244, 245)
        cv2.rectangle(a, (p[0] + 1, q[1] + 1), (q[0] - 1, p[1] - 1), color, -1)
        if c in placed:
            symbol(a, placed[c], *mid, 36, TEAL)
        else:
            text(a, str(c + 1), mid[0], mid[1], 24, ORANGE if c == spot else (151, 170, 178), NUM, "center")
    for u in [0, 57, 106, 164.5]:
        v = mapxy([u, 0])
        line(a, v[0], 580, v[0], 922, WIRE)
    for u in [0, 56, 111, 164.5]:
        v = mapxy([0, u])
        line(a, 1343, v[1], 1685, v[1], WIRE)
    for j, pt, cell in r.added[:n]:
        x, y = mapxy(pt)
        cv2.circle(a, (x, y), 4, WHITE, -1, cv2.LINE_AA)
        cv2.circle(a, (x, y), 3, TEAL, -1, cv2.LINE_AA)
        if (i - j) < 110:
            cv2.circle(a, (x, y), 8, TEAL, 2, cv2.LINE_AA)
    if i < len(r.force) and r.phase[i] in ("N1", "N3", "N4", "UNLOAD", "REFRESH") and spot >= 0:
        # Current search location below comes from the planner's ray plus the
        # decoded tool pose. It is not a contact or an observed hole outline.
        if np.isfinite(r.measured[i]).all():
            k = r.kind[i]
            M = r.rotation[i]
            rim = CAT[k].rim
            tip = r.measured[i] + M @ rim[np.argmin(rim @ M[2])]
            x, y = mapxy(tip[:2] - BOARD[:2])
            d = r.direction[i] * [1, -1]
            if 1331 <= x <= 1697 and 568 <= y <= 934:
                cv2.circle(a, (x, y), 7, WHITE, -1, cv2.LINE_AA)
                cv2.circle(a, (x, y), 5, ORANGE, -1, cv2.LINE_AA)
                if abs(d).sum() > 0.2:
                    cv2.arrowedLine(
                        a,
                        (x, y),
                        tuple(np.rint(d * 22 + [x, y]).astype(int)),
                        ORANGE,
                        2,
                        cv2.LINE_AA,
                        tipLength=0.40,
                    )
    u = 1722
    text(a, "已完成探测", u, 609, 22, SUB)
    text(a, f"{r.closed_probes[i]:03d}", u - 2, 652, 43, INK, NUM)
    line(a, u, 690, 1881, 690, WIRE)
    text(a, "入图点数", u, 718, 22, SUB)
    text(a, f"{n:03d}", u - 2, 760, 43, TEAL, NUM)
    line(a, u, 798, 1881, 798, WIRE)
    text(a, "已装件数", u, 828, 22, SUB)
    text(a, f"{complete}", u - 2, 873, 43, TEAL, NUM)
    text(a, "/ 9", u + 34, 877, 25, SUB, MONO)


def strip(r, complete, current):
    a = np.full((110, W, 3), INK, dtype="u1")
    for j, k in enumerate(SEQUENCE):
        x = 20 + j * 209
        done = j < complete
        now = k == current and not done
        if j > 0:
            line(a, x - 2, 26, x - 2, 84, (50, 79, 91))
        if now:
            a[:5, x + 7 : x + 199] = WARM
        col = MINT if done else WHITE if now else (153, 174, 184)
        symbol(a, k, x + 42, 55, 43, col if not now else WARM)
        text(a, f"{j + 1:02d}", x + 80, 33, 19, col if not now else WARM, NUM)
        text(a, SHORT[k], x + 79, 69, 24, col, BOLD)
        if done:
            checkmark(a, x + 172, 32, MINT)
    return a


def trend(a, r, i):
    x0, x1, y0, y1 = 835, 1256, 872, 936
    j = min(i + 1, len(r.force))
    curve = r.mag[max(0, j - 201) : j]
    v = np.isfinite(curve)
    peak = max(0.5, float(np.max(curve[v], initial=0.0)))
    scale = np.ceil(peak * 2) * 0.5
    text(a, "双指触觉估计合力", 630, 866, 21, SUB)
    value = f"{curve[-1]:.2f}" if i < len(r.force) and np.isfinite(curve[-1]) else "—"
    text(a, value, 628, 915, 39, TEAL if value != "—" else SUB, NUM if value != "—" else REGULAR)
    text(a, "N", 748, 919, 24, SUB, MONO)
    text(a, "近 4 秒", x0, 854, 17, SUB)
    text(a, f"图轴上限 {scale:.1f} N", x1, 854, 17, SUB, REGULAR, "right")
    line(a, x0, y1, x1, y1, WIRE, 1)
    line(a, x0, y0, x1, y0, WIRE)
    X = np.rint(x1 - (np.arange(len(curve))[::-1]) * (x1 - x0) / 200.0).astype("i4")
    Y = np.rint(y1 - np.nan_to_num(curve) * (y1 - y0) / scale).astype("i4")
    ix = np.flatnonzero(v)
    for group in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1):
        if len(group) > 1:
            q = np.column_stack((X[group], Y[group]))
            cv2.polylines(a, [q], False, TEAL, 2, cv2.LINE_AA)
    if v[-1] and i < len(r.force):
        cv2.circle(a, (x1, int(Y[-1])), 4, TEAL, -1, cv2.LINE_AA)


def header(r):
    a = np.full((H, W, 3), PAPER, dtype="u1")
    a[:84] = INK
    a[22:61, 33:40] = WARM
    text(a, "FMB_small", 58, 41, 32, WHITE, BOLD)
    line(a, 253, 21, 253, 62, (86, 111, 125))
    text(a, "触觉盲装配", 279, 41, 31, WHITE, BOLD)
    text(a, "KUKA LBR iiwa 14", 488, 43, 23, (182, 209, 220), REGULAR)
    text(a, "水平板   /   双指视触觉   /   无外部视觉", 782, 43, 22, (206, 222, 228))
    text(a, f"种子  {r.seed}", 1268, 43, 27, MINT, BOLD)
    line(a, 1421, 21, 1421, 62, (86, 111, 125))
    text(a, "仿真时钟", 1453, 42, 24, (206, 222, 228))
    a[84:962, 1296:1308] = PAPER
    a[510:962, 1308:] = WHITE
    text(a, "触觉地图", 1341, 546, 27, INK, BOLD)
    text(a, "格内编号为孔区", 1882, 548, 19, SUB, REGULAR, "right")
    cv2.circle(a, (1348, 943), 5, TEAL, -1, cv2.LINE_AA)
    text(a, "已入图接触点", 1362, 943, 18, SUB)
    cv2.circle(a, (1512, 943), 5, ORANGE, -1, cv2.LINE_AA)
    text(a, "尖端估计与探测方向", 1526, 943, 18, SUB)
    a[822:962, 0:1296] = WHITE
    line(a, 595, 848, 595, 939, WIRE)
    return a


# Per-identity 3-D changes from the most recent actual, contiguous FREE_HOLD.
# This panel is decoded post hoc for display only. Missing markers have a
# distinct colour, and are never silently replaced with an estimated pose.
PAD_LIMIT = 0.12


def pad_maps(r):
    mask = np.zeros(r.n, bool)
    mask[r.display] = True
    mask &= (r.cell >= 0) & np.isin(r.phase, ["N1", "N3", "N4", "UNLOAD", "REFRESH"])
    needed = mask | (r.phase == "FREE_HOLD")
    maps = {}
    ref = None
    hold = []
    tool = None
    a = 0
    for batch in blocks(r.root / "markers_digital.npz", r.n - 1):
        for offset in np.flatnonzero(needed[a : a + len(batch)]):
            i = a + int(offset)
            marker = batch[offset]
            valid = np.isfinite(marker).all(2) & (np.abs(marker).max(2) < 3)
            if r.phase[i] == "FREE_HOLD":
                if r.phase[i - 1] != "FREE_HOLD":
                    hold = []
                    ref = None
                hold.append(np.where(valid[..., None], marker, np.nan))
                if r.phase[i + 1] != "FREE_HOLD":
                    check(len(hold) == 64, "short local tare in movie")
                    tool = r.kind[i]
                    ref = np.nanmedian(np.asarray(hold), axis=0)
                    check(np.isfinite(ref).all(), "incomplete reference for marker graphics")
                    hold.clear()
                continue
            check(ref is not None and tool == r.kind[i], "no local tactile baseline")
            shift = np.linalg.norm(marker - ref, axis=2)
            # One byte per point. Reserve 255 for missing data.
            h = np.where(valid, np.minimum(1.0, shift / PAD_LIMIT) * 254, 255)
            maps[i] = np.rint(h).astype("u1").reshape(2, 20, 20)[:, ::-1, :]
        a += len(batch)
    check(a == r.n - 1 and len(maps) == int(mask.sum()), "incomplete pad readout")
    return maps


def pad_legend():
    scale = np.array(
        [(23, 67, 92), (23, 113, 138), (38, 172, 167), (146, 220, 178), (251, 231, 141), (248, 147, 56)]
    )
    lut = np.empty((256, 3), "u1")
    for j in range(3):
        lut[:255, j] = np.interp(np.linspace(0, len(scale) - 1, 255), np.arange(len(scale)), scale[:, j])
    lut[255] = (122, 130, 139)
    a = np.full((229, 306, 3), INK, dtype="u1")
    text(a, "标记位移变化", 17, 23, 21, WHITE, BOLD)
    text(a, "相对本次空载", 287, 23, 17, (196, 217, 225), REGULAR, "right")
    for x, title in [(18, "左指"), (168, "右指")]:
        text(a, title, x + 60, 54, 18, MINT, REGULAR, "center")
    text(a, "0", 17, 209, 17, WHITE, MONO)
    text(a, f"≥{PAD_LIMIT:.2f} mm", 289, 209, 17, WHITE, REGULAR, "right")
    a[205:214, 41:187] = lut[np.rint(np.linspace(0, 254, 146)).astype(int)]
    return a, lut


def pad_panel(a, g, i):
    maps = g.pads.get(int(i))
    if maps is None:
        return
    b = a[569:798, 24:330]
    b[:] = g.legend
    for side, x in enumerate((18, 168)):
        b[70:190, x : x + 120] = cv2.resize(g.lut[maps[side]], (120, 120), interpolation=cv2.INTER_NEAREST)


def probe_note(r, i):
    j = int(r.closed_probes[i]) - 1
    if j < 0:
        return None
    time, cell, added, reason, kind = r.notes[j]
    if i - time > 150 or r.phase[i] not in ("MAP_WAIT", "DESIGN_WAIT", "CLEARANCE"):
        return None
    if added:
        label = "孔缘点已入图"
    elif reason == "short_flank":
        label = "轴端余量不足，取消偏转"
    elif reason == "withdrawal_alert":
        label = "撤回预警，丢弃观测"
    elif reason == "accepted":
        label = "候选通过，未新增点"
    else:
        label = {
            "no_wall": "未获得稳定孔缘点",
            "plane": "触及实料表面",
            "obstructed_descent": "浅探遇阻",
            "rim": "支撑未通过复核",
            "shallow": "下探深度不足",
        }.get(kind, "本次未新增点")
    return f"{cell + 1} 号区    /    {label}", added


class Graphics:
    def __init__(self, r):
        self.r = r
        self.scene = Scene(r.origin, r.R)
        self.pads = pad_maps(r)
        self.legend, self.lut = pad_legend()
        self.static = header(r)
        self.working = self.static.copy()
        self.strips = [strip(r, j, k) for j, k in enumerate((*SEQUENCE, -1))]
        self.r.mag = np.linalg.norm(r.force, axis=1)
        with np.load(r.root / "telemetry.npz") as t:
            r.rotation = t["R"]
        self.arc = np.zeros(r.n)
        for seg in r.segments:
            if seg["stage"] not in ("N4", "N2"):
                continue
            a, b = seg["a"], seg["b"]
            # Relative movement of the measured rigid marker fit since onset.
            dR = r.rotation[a:b] @ r.rotation[a - 1].T
            self.arc[a:b] = np.rad2deg(
                np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
            )

    def frame(self, i):
        r = self.r
        a = self.working
        a[:] = self.static
        main, whole = self.scene.pair(r.joints[i], r.objects[i], r.focus[i, :3], r.focus[i, 3])
        a[84:822, :1296] = main
        a[84:498, 1308:] = whole
        # State labels describe sequential measurement events. The two
        # rendered views use audited poses only after scoring has ended.
        digits(a, clock(r.stamp[i]), 1604, 41, 31, WHITE, NUM)
        a[105:150, 24:332] = DEEP
        text(a, "离线三维回放   /   连续变速", 43, 127, 22, WHITE, BOLD)
        text(a, "整臂视角", 1335, 116, 23, SUB, BOLD)
        pad_panel(a, self, i)
        note = probe_note(r, i)
        if note:
            a[747:799, 24:421] = INK
            text(a, note[0], 43, 773, 23, MINT if note[1] else WHITE, BOLD)
        if r.phase[i] in ("ENTRY_TEST", "INSERT", "SEAT", "RESEAT", "RELAX", "VERIFY_UNLOAD"):
            delta = r.plane - r.measured[i, 2] - np.max(CAT[r.kind[i]].rim @ r.rotation[i, 2])
            a[105:150, 919:1272] = DEEP
            text(a, "本拍最浅深度估计", 936, 127, 21, WHITE, BOLD)
            text(a, f"{delta:.2f} mm", 1252, 127, 23, MINT, NUM, "right")
            if r.entry[i] and r.phase[i] in ("ENTRY_TEST", "INSERT"):
                a[159:233, 919:1272] = DEEP
                text(a, "入孔时四拍下限", 936, 181, 21, WHITE, BOLD)
                text(a, f"{r.entry_low[i]:.4f} mm", 1252, 181, 22, MINT, NUM, "right")
                text(a, "超过 1.65 mm，低载与姿态检查通过", 936, 213, 18, WHITE)
        if r.phase[i] in ("N2", "N4"):
            a[105:150, 999:1272] = DEEP
            text(a, "相对偏转", 1017, 127, 21, WHITE, BOLD)
            text(a, f"{self.arc[i]:.2f}°", 1252, 127, 23, MINT, NUM, "right")
        if np.isfinite(r.flank[i]):
            top = 159 if r.phase[i] == "N4" else 105
            a[top : top + 45, 934:1272] = DEEP
            text(a, "偏转前轴端余量", 952, top + 22, 21, WHITE, BOLD)
            shade = (255, 188, 105) if r.flank_veto[i] else MINT
            text(a, f"{r.flank[i]:.3f} mm", 1252, top + 22, 23, shade, NUM, "right")
        stage = r.phase[i]
        label = PHASES[stage][0]
        role = r.role[i]
        k = r.held[i]
        if stage == "N1" and r.cell[i] < 0:
            label = "触面定高" if r.completed[i] == 0 else "换件后复核板高"
        if stage == "UNLOAD" and r.cell[i] < 0:
            label = "抬升与净空确认"
        if stage == "UNLOAD" and r.flank_veto[i]:
            label = "取消偏转并卸载"
        if stage == "ENTRY_TEST" and r.entry[i]:
            label = "各轴入孔已确认"
        if stage == "INSERT" and r.entry[i]:
            label = "确认入孔后低速插入"
        if stage == "SETTLE":
            label = "九件装配完成"
        text(a, label, 34, 868, 31, INK, BOLD)
        text(a, stage, 558, 871, 20, TEAL, NUM, "right")
        if role:
            act = {"global": "全局探索", "local": "局部探索", "assembly": "试装"}[role]
            if r.finer_pitch[i]:
                act = f"{r.finer_pitch[i]} mm 补探"
            detail = (
                f"动作 {r.decision[i]:03d}    /    {act}    /    {r.cell[i] + 1} 号区    /    {SHORT[k]}"
            )
        elif stage == "SETTLE":
            detail = "夹爪已退出    /    静置后独立评分"
        elif stage in ("RELEASE", "RELAX", "RETREAT"):
            detail = f"{SHORT[k]}    /    到位后松开并撤离"
        elif stage == "DESIGN_WAIT":
            detail = f"{SHORT[k]}    /    全局探索、局部探索与试装"
        elif stage in ("N1", "N2", "UNLOAD", "FIT_WAIT"):
            detail = f"{SHORT[k]}    /    水平板面参考"
        elif stage == "CLEARANCE":
            detail = f"{SHORT[k]}    /    保持净空并调整姿态" if r.kind[i] >= 0 else "空爪    /    转移至料盘"
        else:
            detail = f"{SHORT[k]}    /    取件与空载标定"
        text(a, detail, 35, 921, 23, SUB)
        grid(a, r, i)
        trend(a, r, i)
        a[962:970] = WIRE
        a[962:970, : int(W * i / (r.n - 1))] = TEAL
        a[970:] = self.strips[int(r.completed[i])]
        return a
