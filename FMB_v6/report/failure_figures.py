"""Losses by phase, and local support margin in the sealed blind runs."""

from collections import Counter

import numpy as np

from report.charts import BLUE, RED
from report.diagrams import EDGE, INK, ORANGE, SUB, TEAL, Canvas

LABELS = ["认证未通过", "未形成偏转窗口", "偏转或拟合失败", "合格但未入图", "已入图"]
COLORS = [ORANGE, BLUE, "#886198", "#ac8b37", TEAL]


def stage(row):
    if row["added"]:
        return 4
    if row["accepted"]:
        return 3
    if row["pivot"]:
        return 2
    if row["scan"]:
        return 1
    return 0


def bending(trace):
    """Keep the quiet onset leg visible without hiding the terminal spike."""
    g = Canvas(990, 302)
    g.rect(0, 0, 990, 302, "white")
    x0, end = 77, 708
    time = np.array([r["rel_ms"] for r in trace])
    x = x0 + (time + 800) * (end - x0) / 800
    h = 166
    # Explicitly exclude the last sample from the small bending panel.
    last = trace[-1]
    y = np.array([r["moment_Nmm"] for r in trace[:-1]])
    assert max(y) < 6 and time[-1] == 0
    g.txt(x0, 26, "触觉力矩模 / N·mm　 ·　 至末拍前 20 ms", 19, INK, 600)
    for j in (0, 2, 4, 6):
        hh = 211 - h * j / 6
        g.txt(56, hh + 6, j, 17, SUB, 400, "end")
        g.path([(x0, hh), (end, hh)], EDGE, 1.0)
    for t in range(-800, 1, 200):
        xx = x[time == t][0]
        g.txt(xx, 237, t, 17, SUB, 400, "middle")
    ys = 211 - h * y / 6
    g.path(np.c_[x[:-1], ys], TEAL, 3)
    for xx, yy, ts in zip(x[:-1], ys, time[:-1]):
        g.dot(xx, yy, 5 if ts == -580 else 2.7, ORANGE if ts == -580 else TEAL)
    xx = x[time == -580][0]
    g.path([(xx, 45), (xx, 211)], ORANGE, 1.8, "none", "4 5")
    g.txt(xx + 13, 69, "−580 ms  预载骤降", 18, ORANGE, 600)
    g.txt(388, 276, "相对最后一次观测的时间 / ms", 18, SUB, 400, "middle")
    g.rect(745, 9, 238, 272, "#f8f1e9")
    g.txt(764, 40, "0 ms  /  末拍另列", 19, ORANGE, 600)
    for i, (label, number) in enumerate(
        [
            ("触觉力矩模", f"{last['moment_Nmm']:.2f} N·mm"),
            ("触觉合力模", f"{last['norm_N']:.3f} N"),
            ("重放姿态单拍变化", f"{last['audit_angle_step_deg']:.3f}°"),
        ]
    ):
        g.txt(766, 76 + i * 71, label, 17, SUB)
        g.txt(766, 106 + i * 71, number, 23, INK, 700)
    g.save("preload_stop")


def recovery_path(guards):
    """Compare the two four-sample marker histories and the four planned headings."""
    g = Canvas(990, 294)
    g.rect(0, 0, 990, 294, "white")
    for i, event in enumerate(guards[:2]):
        tau = np.array(event["bending_Nmm"])
        assert len(tau) == 4 and max(tau) < 8
        x0 = 51 + i * 318
        x = x0 + np.arange(4) * 73
        g.txt(x0 - 19, 21, f"第 {event['step']} 步   力矩模 / N·mm", 18, INK, 600)
        for tick in range(0, 9, 2):
            y = 221 - tick * 21
            g.txt(x0 - 12, y + 6, tick, 16, SUB, 400, "end")
            g.path([(x[0] - 3, y), (x[-1] + 16, y)], EDGE, 1)
        xy = np.c_[x, 221 - tau * 21]
        g.path(xy[:3], BLUE, 3.8)
        g.path(xy[2:], ORANGE, 3.8)
        for j, (xx, yy) in enumerate(xy):
            color = BLUE if j < 3 else ORANGE
            g.dot(xx, yy, 5, color)
            g.txt(
                xx + (0, 0, -14, 18)[j],
                118 if j < 3 else yy - 14,
                f"{tau[j]:.2f}",
                16.5,
                color,
                600,
                "middle",
            )
            g.txt(xx, 246, (j - 3) * 20, 16, SUB, 400, "middle")
        g.txt(x0 + 112, 278, "相对触发时刻 / ms", 17, SUB, 400, "middle")
    g.rect(645, 1, 342, 290, "#f1f6f7")
    g.txt(817, 28, "同一工位的四次横扫方向", 19, INK, 600, "middle")
    mid = np.array([815.0, 141.0])
    g.path([(676, 141), (948, 141)], EDGE, 1.2)
    g.path([(815, 45), (815, 233)], EDGE, 1.2)
    g.txt(963, 147, "+X", 15, SUB, 400, "middle")
    g.txt(824, 55, "+Y", 15, SUB)
    for r in guards:
        theta = np.deg2rad(r["heading_deg"])
        direction = np.array([np.cos(theta), -np.sin(theta)])
        color = TEAL if r["added"] else ORANGE
        g.arrow(*mid, *(mid + 91 * direction), color, 4)
        x, y = mid + 117 * direction
        g.txt(x, y + 7, f"{r['step']}", 21, color, 700, "middle")
    g.dot(*mid, 4, INK)
    for x, color, text in [(697, ORANGE, "触发保护"), (834, TEAL, "合格入图")]:
        g.dot(x, 261, 6, color)
        g.txt(x + 14, 268, text, 18, color, 600)
    g.save("preload_recovery")


def loaded_entry(trace, first_three_ms):
    """Separate the slow buildup from the large change in the final two samples."""
    early = [z for z in trace if z["phase"] == "ENTRY_SEARCH" and z["rel_ms"] <= -40]
    t = np.array([z["rel_ms"] for z in early])
    assert t[0] <= first_three_ms < t[-1] and t[-1] == -40
    g = Canvas(990, 283)
    g.rect(0, 0, 990, 283, "white")
    for col, (name, label, cap, limit, color) in enumerate(
        [
            ("opposing_N", "反向水平分力 / N", 0.20, 0.080, BLUE),
            ("moment_Nmm", "力矩模 / N·mm", 10.0, 1.8, TEAL),
        ]
    ):
        x0, x1 = 73 + 487 * col, 471 + 487 * col
        g.txt(x0 - 18, 23, label, 19, INK, 600)
        g.txt(x1, 23, "认证段至 −40 ms", 16, SUB, 400, "end")
        for tick in np.linspace(0, cap, 5):
            y = 210 - 164 * tick / cap
            g.txt(x0 - 12, y + 6, f"{tick:.2f}" if not col else f"{tick:g}", 16, SUB, 400, "end")
            g.path([(x0, y), (x1, y)], EDGE, 1)

        def loc(tm):
            return x0 + (tm - t[0]) * (x1 - x0) / (t[-1] - t[0])

        for tick in (-800, -600, -400, -200, -40):
            g.txt(loc(tick), 235, tick, 16, SUB, 400, "middle")
        y = 210 - 164 * limit / cap
        g.path([(x0, y), (x1, y)], ORANGE, 1.6, "none", "6 4")
        g.txt(x1 - 2, y + 20, f"{limit:g}", 16, ORANGE, 600, "end")
        vals = np.array([a[name] for a in early])
        assert np.min(vals) >= 0 and np.max(vals) <= cap
        xy = np.c_[loc(t), 210 - 164 * vals / cap]
        g.path(xy, color, 3.0)
        for (x, y), tm in zip(xy, t):
            g.dot(x, y, 2.35, color)
            if tm == first_three_ms:
                g.path([(x, 46), (x, 210)], ORANGE, 1.5, "none", "4 4")
                g.dot(x, y, 5.4, ORANGE)
                g.txt(x + 10, 66, f"−{abs(tm)} ms", 16, ORANGE, 600)
    g.txt(495, 272, "相对最后一帧反馈的时间 / ms", 17.5, SUB, 400, "middle")
    g.save("loaded_entry")


def waterfall(probes):
    c = Canvas(990, 665)
    c.rect(0, 0, 990, 665, "white")
    for x, label, col in zip([10, 174, 388, 602, 827], LABELS, COLORS):
        c.rect(x, 7, 16, 16, col)
        c.txt(x + 24, 23, label, 18, INK, 500)
    by = {}
    for row in probes:
        by.setdefault(row["seed"], Counter())[stage(row)] += 1
    maximum = max(sum(group.values()) for group in by.values())
    mark = 100 if maximum > 390 else 50
    right = int(np.ceil(maximum / mark)) * mark
    start = 87
    scale = 731 / right
    c.txt(11, 61, "种子", 17, SUB, 600)
    c.txt(979, 61, "入图 / 探测", 17, SUB, 600, "end")
    for t in range(0, right + 1, mark):
        x = start + t * scale
        c.txt(x, 61, t, 16, SUB, 500, "middle")
        c.path([(x, 70), (x, 637)], EDGE, 0.8)
    for j, (seed, b) in enumerate(sorted(by.items())):
        y = 77 + j * 28
        x = start
        c.txt(31, y + 15, seed, 18, INK, 600, "middle")
        for k, n in enumerate(COLORS):
            c.rect(x, y, b[k] * scale, 19, n)
            x += b[k] * scale
        c.txt(979, y + 15, f"{b[4]} / {sum(b.values())}", 17, INK, 500, "end")
    c.txt(451, 660, "闭合工位探测次数", 17, SUB, 500, "middle")
    c.save("probe_exit")


def flank(checks):
    c = Canvas(990, 413)
    c.rect(0, 0, 990, 413, "white")
    c.txt(13, 24, "复核次数", 18, SUB, 600)
    for j, (color, label) in enumerate([(RED, "支撑不足"), (BLUE, "其他未入图"), (TEAL, "入图")]):
        x = 429 + 185 * j
        c.rect(x, 8, 18, 18, color)
        c.txt(x + 28, 24, label, 18, INK, 500)
    bins = np.arange(0.20, 0.88, 0.04).round(4)
    hist = np.array(
        [
            np.bincount(
                np.searchsorted(bins, [r["flank_min_mm"] for r in checks if f(r)], side="right"),
                minlength=len(bins) + 1,
            )
            for f in (
                lambda x: x["flank_veto"],
                lambda x: not x["added"] and not x["flank_veto"],
                lambda x: x["added"],
            )
        ]
    )
    maxval = max(1, int(hist.sum(0).max()))
    step = int(max(1, np.ceil(maxval / 5)))
    for i in range(6):
        y = 315 - 51 * i
        c.txt(62, y + 6, i * step, 17, SUB, 500, "end")
        c.path([(75, y), (974, y)], EDGE, 1)
    width = 892 / hist.shape[1]
    for j, column in enumerate(hist.T):
        x = 76 + width * j
        h = 315
        for i, n in enumerate(column):
            dh = 51 * n / step
            c.rect(x + 2, h - dh, width - 4, dh, (RED, BLUE, TEAL)[i])
            h -= dh
        if column.sum():
            c.txt(x + width / 2, h - 6, column.sum(), 15, INK, 500, "middle")
    for j, edge in enumerate(bins):
        x = 76 + width * (j + 1)
        if edge == 0.48:
            c.path([(x, 37), (x, 321)], RED, 2.4, dash="6 4")
            c.txt(x, 365, "0.48", 18, RED, 700, "middle")
        elif j % 2 == 0:
            c.txt(x, 340, f"{edge:.2f}", 16, SUB, 500, "middle")
    c.txt(501, 400, "候选支点在末三拍中的最小轴向余量（mm）", 19, INK, 500, "middle")
    c.save("flank_hist")
