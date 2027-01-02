"""Bilingual instrument graphics for the continuous horizontal FMB replay."""

from functools import lru_cache

import cv2
import numpy as np

from blind.feature import feature
from blind.geometry import rz
from tools.movie_paint import (
    BOLD,
    DEEP,
    INK,
    MINT,
    MONO,
    NUM,
    PAPER,
    REGULAR,
    SHORT,
    SUB,
    TEAL,
    WARM,
    WHITE,
    WIRE,
    H,
    W,
    checkmark,
    clock,
    digits,
    line,
    text,
)
from tools.movie_panel import MapPanel
from tools.movie_timeline import CAT, PHASES, SEQUENCE, check
from tools.optical_tape import blocks
from tools.replay_scene import Scene


def symbol(a, k, x, y, size, c):
    p = np.concatenate(CAT[k].tips)
    mid = 0.5 * (p.min(0) + p.max(0))
    scale = size / np.ptp(p, axis=0).max()
    for q in CAT[k].tips:
        xy = np.rint(((q - mid) * [scale, -scale] + [x, y]) * 16.0).astype("i4")
        cv2.fillPoly(a, [xy], c, cv2.LINE_AA, shift=4)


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
    mask &= (r.cell >= 0) & np.isin(r.phase, ["N1", "ENTRY_SEARCH", "N3", "N4", "UNLOAD", "REFRESH"])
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
    elif reason == "entry_boundary":
        label = "到达边界，未确认浅入"
    elif reason == "short_flank":
        label = "轴端余量不足，取消偏转"
    elif reason == "preload_collapse":
        label = "预载骤降，停止寻壁"
    elif reason in ("entry_overload", "entry_guard", "entry_grip_or_clearance"):
        label = "浅入认证触发保护"
    elif reason in ("compressive_contact", "axial_contact", "load_ceiling", "rapid_loading"):
        label = "受载保护，本次未取点"
    elif reason in ("return_stall", "reverse_load"):
        label = "退让异常，本次未取点"
    elif reason.startswith("pivot_"):
        label = "偏转异常，撤销候选"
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
    return f"第 {r.decision[time]} 步    /    {cell + 1} 号区    /    {label}", added


@lru_cache(maxsize=160)
def cap_panel(k, heading):
    """Plan view of known peg in its command orientation. No hole or contact truth."""
    t, f = CAT[k], feature(k)
    y = np.deg2rad(heading)
    R = rz(y) @ f.Q
    v = t.rim @ R.T
    local = v[:, :2]
    shift = (np.min(local, axis=0) + np.max(local, axis=0)) * 0.5
    xy = np.rint((local - shift) * [1.95, -1.95] + [71, 72]).astype("i4")
    panel = np.full((145, 306, 3), DEEP, dtype="u1")
    for part in np.split(xy, np.cumsum([len(x) for x in t.tips])[:-1]):
        cv2.fillPoly(panel, [part], (62, 104, 119), cv2.LINE_AA)
        cv2.polylines(panel, [part], True, MINT, 2, cv2.LINE_AA)
    tip = xy[f.index]
    d = np.array([np.cos(y), -np.sin(y)])
    cv2.circle(panel, tip, 6, WARM, -1, cv2.LINE_AA)
    cv2.arrowedLine(
        panel,
        tuple(np.rint(tip - d * 23).astype(int)),
        tuple(np.rint(tip + d * 17).astype(int)),
        (255, 196, 104),
        2,
        cv2.LINE_AA,
        tipLength=0.23,
    )
    text(panel, "固定探测区", 150, 33, 22, WHITE, BOLD)
    text(panel, f"倾角  {np.rad2deg(f.tilt):.1f}°", 150, 77, 20, MINT)
    text(panel, f"方向  {heading:.1f}°", 150, 112, 20, MINT)
    return panel


def probe_panel(a, r, i):
    stage = r.phase[i]
    if r.cell[i] < 0 or stage not in ("FREE_HOLD", "N1", "ENTRY_SEARCH", "N3", "N4"):
        return
    k = int(r.kind[i])
    if r.contact_zone[i] != feature(k).index:
        raise ValueError("mismatched feature label")
    a[160:305, 24:330] = cap_panel(k, r.heading[i])
    if stage not in ("N1", "ENTRY_SEARCH", "N3") or np.isfinite(r.flank[i]):
        return
    delta = r.plane - r.measured[i, 2] - np.min(CAT[k].rim @ r.rotation[i, 2])
    a[105:198, 901:1272] = DEEP
    text(a, "尖端深度估计", 918, 131, 22, WHITE, BOLD)
    text(a, f"{delta:.3f} mm", 1251, 131, 22, MINT, NUM, "right")
    if stage == "N1":
        msg = "竖直下探　目标 0.64 mm"
    elif stage == "ENTRY_SEARCH":
        msg = "前进刚度高　侧向与高度柔顺"
        if r.entry_result[i] == "entry_boundary":
            msg = "已到探测边界，停止滑动"
        elif r.entry_result[i] in ("entry_overload", "entry_guard", "entry_grip_or_clearance"):
            msg = "保护中止，撤销本次观测"
        elif r.confirmation[i]:
            msg = f"浅入与低载复核　{int(r.confirmation[i])} / 4 拍"
        a[198:279, 901:1272] = DEEP
        trigger = {"plane": "触板", "obstructed_descent": "受阻", "shallow": "深度不足"}[r.origin_reason[i]]
        text(a, f"{trigger}后贴板", 918, 218, 19, WHITE)
        value = max(0.0, r.progress[i])
        text(a, f"{value:.2f} / {r.search_limit[i]:.2f} mm", 1251, 218, 18, MINT, NUM, "right")
        a[249:257, 918:1251] = (71, 100, 115)
        right = 918 + round(np.clip(value / r.search_limit[i], 0.0, 1.0) * 333)
        a[249:257, 918:right] = MINT
    else:
        msg = ("认证通过" if r.recovered[i] else "直接浅入") + "　定高与侧向柔顺"
        if r.hold[i]:
            msg = f"孔壁预载复核　{int(r.hold[i])} / 5 拍"
    text(a, msg, 918, 172, 20, MINT)


class Graphics:
    def __init__(self, r):
        self.r = r
        self.scene = Scene(r.origin, r.R)
        self.pads = pad_maps(r)
        self.legend, self.lut = pad_legend()
        self.static = header(r)
        self.map_panel = MapPanel(r.board)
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
        probe_panel(a, r, i)
        note = probe_note(r, i)
        if note:
            a[747:799, 24:530] = INK
            text(a, note[0], 43, 773, 21, MINT if note[1] else WHITE, BOLD)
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
            if r.extended[i]:
                label = "换件后在扩展位置测高"
        if stage == "UNLOAD" and r.entry_result[i] == "entry_boundary":
            label = "触及边界后卸载"
        if stage == "UNLOAD" and r.cell[i] < 0:
            label = "抬升与净空确认"
        if stage == "UNLOAD" and r.flank_veto[i]:
            label = "取消偏转并卸载"
        if stage == "UNLOAD" and r.unload_reason[i] == "preload_collapse":
            label = "预载骤降，停止并卸载"
            values = r.collapse_history[i]
            a[105:252, 901:1272] = DEEP
            text(a, "触发时末四拍力矩模", 919, 130, 22, WHITE, BOLD)
            text(a, "N·mm", 1251, 130, 20, MINT, REGULAR, "right")
            for j, tau in enumerate(values):
                x = 957 + j * 86
                text(a, f"{tau:.2f}", x, 171, 23, MINT if j < 3 else WARM, NUM, "center")
                text(a, ("−60", "−40", "−20", "0 ms")[j], x, 201, 17, WHITE, REGULAR, "center")
            text(a, "末拍低于前三拍峰值的一半", 919, 232, 18, WHITE)
        if stage == "UNLOAD" and r.unload_reason[i] in (
            "entry_overload",
            "entry_guard",
            "entry_grip_or_clearance",
        ):
            label = "浅入保护，停止并卸载"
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
            detail = (
                f"{SHORT[k]}    /    保持净空并调整姿态" if r.kind[i] >= 0 else "空爪    /    转移至料盘"
            )
        else:
            detail = f"{SHORT[k]}    /    取件与空载标定"
        text(a, detail, 35, 921, 23, SUB)
        self.map_panel.paint(a, r, i)
        trend(a, r, i)
        a[962:970] = WIRE
        a[962:970, : int(W * i / (r.n - 1))] = TEAL
        a[970:] = self.strips[int(r.completed[i])]
        return a
