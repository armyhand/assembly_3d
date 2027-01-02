"""Static, print-sized diagnostic figures built only from the terminal records."""

import csv
import io
import zipfile

import numpy as np

from report.charts import BLUE, RED, ROOT, draw_line, frame
from report.diagrams import INK, LIGHT, ORANGE, SUB, TEAL, Canvas
from tools.v6_evidence import parse
from tools.v6_results import require


def trace(archive, seed, start):
    z = [r for r in archive if r["seed"] == seed and r["rel_ms"] >= start]
    require(z[0]["rel_ms"] == start and z[-1]["rel_ms"] == 0, "bad plot range")
    return {
        k: np.array([p[k] for p in z], dtype=float)
        for k in z[0]
        if k not in ("tool", "phase", "source_phase", "gate_reconstructed")
    }


def key(g, x, y, text, col, dash="none"):
    g.path([(x, y), (x + 40, y)], col, 3.8, dash=dash)
    g.txt(x + 50, y + 6, text, 19, INK, 500)


def rise(archive):
    g = Canvas(970, 364)
    g.txt(7, 28, "指垫估计合力（N）", 20, INK, 600)
    key(g, 290, 21, "横扫或保持", TEAL)
    key(g, 529, 21, "进入卸载", ORANGE)
    key(g, 752, 21, "2.6 N 保护线", RED, "8 5")
    for i, seed in enumerate((18, 21, 28)):
        v = trace(archive, seed, -160)
        tt = v["rel_ms"]
        ff = v["norm_N"]
        mask = v["withdrawal_tick"] > 0
        l = 59 + 315 * i
        x, y = frame(g, l, 100, 253, 183, (-160, 0), (0, 5), [-160, -80, 0], [0, 2, 4], f"种子 {seed}")
        g.path([(l, y(2.6)), (l + 253, y(2.6))], RED, 2, dash="8 5")
        for j, t in enumerate(tt):
            c = ORANGE if mask[j] else TEAL
            if j:
                g.path([(x(tt[j - 1]), y(ff[j - 1])), (x(t), y(ff[j]))], c, 3.5)
            if mask[j]:
                g.rect(x(t) - 4.5, y(ff[j]) - 4.5, 9, 9, c)
            else:
                g.dot(x(t), y(ff[j]), 4.1, c)
        g.txt(x(0) - 15, y(ff[-1]) - 10, f"{ff[-1]:.3f}", 20, ORANGE, 700, "end")
    g.txt(485, 352, "距停机的时间（ms）", 19, SUB, 500, "middle")
    g.save("failure_n3")


def lifting(archive):
    v = trace(archive, 13, -600)
    g = Canvas(970, 433)
    key(g, 14, 20, "夹爪上升量", TEAL)
    key(g, 299, 20, "触觉估计的尖端上升量", BLUE, "10 5")
    key(g, 676, 20, "离线尖端上升量", ORANGE, "3 4")
    t = v["rel_ms"]
    x, y = frame(g, 99, 93, 820, 116, (-600, 0), (-0.035, 0.565), [], [0, 0.25, 0.5], "相对上升量（mm）")
    draw_line(g, x, y, t, v["hand_lift_mm"], TEAL, 3.4)
    for name, color, dash in [("depth_mm", BLUE, "10 5"), ("audit_max_depth_mm", ORANGE, "3 4")]:
        z = v[name][0] - v[name]
        draw_line(g, x, y, t, z, color, 3.1, dash)
    x, y = frame(
        g,
        99,
        275,
        820,
        100,
        (-600, 0),
        (-1, 0.3),
        [-600, -500, -400, -300, -200, -100, 0],
        [-1, -0.5, 0],
        "估计轴向反力（N）",
    )
    g.path([(x(-600), y(-0.75)), (x(0), y(-0.75))], RED, 1.9, dash="8 5")
    g.txt(x(-595), y(-0.75) - 8, "−0.75 N", 18, RED, 500)
    draw_line(g, x, y, t, v["fz_N"], TEAL, 3.6)
    for i in (-3, -2, -1):
        g.dot(x(t[i]), y(v["fz_N"][i]), 4.2, RED)
    for yy, yy2 in ((93, 209), (275, 375)):
        g.path([(x(-40), yy), (x(-40), yy2)], SUB, 1.6, dash="4 4")
    g.txt(960, 429, "距停机的时间（ms）", 18, SUB, 500, "end")
    g.save("failure_lift")


def returns(archive):
    g = Canvas(970, 507)
    key(g, 10, 20, "夹爪实退", TEAL)
    key(g, 225, 20, "材料点沿退路位移", BLUE, "8 4")
    key(g, 535, 20, "反力投影", ORANGE)
    key(g, 753, 20, "0.145 N 保护线", RED, "7 5")
    for i, seed in enumerate((14, 19)):
        v = trace(archive, seed, -320)
        t = v["rel_ms"]
        l = 78 + i * 478
        g.txt(l + 179, 77, f"种子 {seed}", 23, INK, 700, "middle")
        x, y = frame(
            g,
            l,
            131,
            365,
            111,
            (-320, 0),
            (-0.1, 1.0),
            [],
            [0, 0.5, 1],
            "沿退路位移（mm）",
            vlines=[(-80, "")],
        )
        for name, c, dash in [("hand_back_mm", TEAL, "none"), ("material_back_mm", BLUE, "8 4")]:
            draw_line(g, x, y, t, v[name], c, 3.8, dash)
            g.dot(x(0), y(v[name][-1]), 4.9, c)
        x, y = frame(
            g,
            l,
            318,
            365,
            119,
            (-320, 0),
            (-0.35, 0.24),
            [-320, -240, -160, -80, 0],
            [-0.3, 0, 0.2],
            "扫掠方向反力投影（N）",
            vlines=[(-80, "")],
        )
        g.path([(l, y(0.145)), (l + 365, y(0.145))], RED, 2, dash="7 5")
        draw_line(g, x, y, t, v["projection_N"], ORANGE, 3.5)
        for j in range(len(t)):
            if t[j] >= -80:
                g.dot(x(t[j]), y(v["projection_N"][j]), 4.3, ORANGE)
    g.txt(485, 501, "距停机的时间（ms）", 19, SUB, 500, "middle")
    g.save("failure_return")


def markers(points):
    g = Canvas(970, 362)
    for x0, col, label in [
        (9, TEAL, "配准内点"),
        (252, ORANGE, "有效但残差超限"),
        (592, "#a5b4be", "无效标记"),
    ]:
        g.rect(x0, 7, 18, 18, col)
        g.txt(x0 + 26, 23, label, 19, INK, 500)
    g.txt(960, 23, "每指 20 × 20", 18, SUB, 500, "end")
    for j, f in enumerate(sorted(set(x["frame"] for x in points))):
        left = 13 + j * 493
        g.rect(left, 53, 452, 308, LIGHT)
        g.txt(
            left + 226,
            82,
            f"{'前一拍' if j == 0 else '停机拍'}　{points[800 * j]['stamp_s']:.3f} s",
            21,
            INK,
            600,
            "middle",
        )
        for i, k in enumerate(("left", "right")):
            subset = [x for x in points if x["side"] == k and x["frame"] == f]
            require(len(subset) == 400, "incomplete marker map")
            x0 = left + 14 + i * 225
            for a in subset:
                x, y = a["marker"] % 20, 19 - a["marker"] // 20
                col = TEAL if a["inlier"] else ORANGE if a["valid"] else "#a5b4be"
                g.rect(x0 + x * 10, 101 + y * 10, 9, 9, col)
            good = sum(a["inlier"] for a in subset)
            tracked = sum(a["valid"] for a in subset)
            g.txt(
                x0 + 100, 337, ("左" if i == 0 else "右") + f"　{good} / {tracked}", 20, INK, 500, "middle"
            )
    g.save("failure_markers")


def prior(name):
    # Historical diagnostics have their own clock and frozen controller.
    # None of these rows is included in the official measurements or score.
    with zipfile.ZipFile(ROOT / "lineage.zip") as z:
        f = io.StringIO(z.read("prior/" + name + ".csv").decode("utf-8-sig"))
        return [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


if __name__ == "__main__":
    archive = prior("failure_trace")
    rise(archive)
    lifting(archive)
    returns(archive)
    markers(prior("marker_residuals"))
