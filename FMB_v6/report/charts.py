"""Print figures for the experiment analysis. Reads sealed tables and measurements only."""

import numpy as np
from scipy.spatial.transform import Rotation

from blind.geometry import ASSETS, BOARD, X_CUTS, Y_CUTS, bounds, catalogue
from report.diagrams import EDGE, INK, LIGHT, ORANGE, SUB, TEAL, Canvas
from report.layout import HERE
from tools.v6_evidence import rows
from tools.v6_results import ORDER_IDS, load, require

DIR = HERE.parent / "results"
ROOT = HERE.parent.parent / "FMB_v6_记录"
CAT = catalogue()
NAMES = ["星形", "AO", "五边形", "三圆", "双轴", "L 形", "六边形", "矩形", "椭圆"]
NAME = dict(zip(ORDER_IDS, NAMES))
BLUE = "#3c6998"
OCHRE = "#ad7329"
GRAY = "#cddade"
RED = "#993d32"
DARK = "#043e42"
PNG = "#ffffff"
COLS = [TEAL, BLUE, OCHRE, "#795b9f", "#ba5344", "#547d38", "#8d466d", "#427c83", "#776446"]
COLOR = dict(zip(ORDER_IDS, COLS))


def matrix(boards, parts):
    g = Canvas(970, 505)
    x0 = 118
    y0 = 95
    wi = 36
    hi = 38
    for x, label, col in [
        (24, "留置合格", TEAL),
        (249, "已释放未合格", RED),
        (520, "已取未释放", OCHRE),
        (766, "未完成取件", "#d4e0e5"),
    ]:
        g.rect(x, 10, 22, 18, col)
        g.txt(x + 34, 28, label, 20, INK, 500)
    g.txt(21, 72, "种子", 19, SUB, 500)
    g.txt(919, 72, "合计", 19, SUB, 500, "middle")
    book = {(p["seed"], p["order"]): p for p in parts}
    for i, b in enumerate(boards):
        xx = x0 + i * wi
        g.txt(xx + wi / 2, 72, b["seed"], 19, INK, 500, "middle")
        for j in range(9):
            yy = y0 + j * hi
            p = book[b["seed"], j + 1]
            color = TEAL if p["accepted"] else RED if p["released"] else OCHRE if p["picked"] else "#d4e0e5"
            g.rect(xx + 2, yy, wi - 4, hi - 4, color)
            if p["accepted"]:
                g.txt(
                    xx + wi / 2, yy + 23, p["probes"], 16 if p["probes"] < 100 else 14, PNG, 500, "middle"
                )
            if p["released"] and not p["accepted"]:
                g.txt(xx + wi / 2, yy + 24, "×", 20, PNG, 700, "middle")
            if p["picked"] and not p["released"]:
                g.dot(xx + wi / 2, yy + 16, 4, PNG)
        g.txt(xx + wi / 2, 478, b["accepted"], 20, DARK, 600, "middle")
    for j in range(9):
        yy = y0 + j * hi
        g.txt(96, yy + 24, NAMES[j], 20, INK, 500, "end")
        g.txt(
            914,
            yy + 24,
            f"{sum(p['accepted'] for p in parts if p['order'] == j + 1)} / 20",
            19,
            TEAL,
            600,
            "middle",
        )
    g.path([(20, 447), (950, 447)], EDGE, 1.5)
    g.txt(96, 478, "合格件数", 19, DARK, 600, "end")
    g.save("completion")


def timeline(boards, parts):
    g = Canvas(970, 711)
    x0 = 85
    y0 = 104
    gap = 27
    top = max(p["operations"] for p in boards)
    end = int(np.ceil(top / 50) * 50)
    xlim = 866
    for i, stem in enumerate(NAMES):
        x = 14 + i * 106
        g.rect(x, 6, 17, 17, COLS[i])
        g.txt(x + 23, 22, stem, 18, INK, 500)

    def s(x):
        return x0 + (xlim - x0) * x / end

    g.txt(10, 73, "种子", 18, SUB)
    g.txt(919, 73, "发起数", 18, SUB, 400, "middle")
    step = 50 if end <= 450 else 100
    for k in range(0, end + 1, step):
        g.txt(s(k), 72, k, 18, SUB, 400, "middle")
        g.path([(s(k), 86), (s(k), 638)], EDGE, 1.2)
    for i, b in enumerate(boards):
        y = y0 + gap * i
        g.txt(52, y + 6, b["seed"], 18, INK, 600, "end")
        g.txt(918, y + 6, b["operations"], 18, SUB, 500, "middle")
        if i % 2 == 0:
            g.path([(x0, y), (xlim, y)], LIGHT, 18)
        n = 0
        for p in [z for z in parts if z["seed"] == b["seed"]]:
            m = n + p["actions_issued"] + p["trials_issued"]
            if m > n:
                g.rect(s(n), y - 8, s(m) - s(n), 16, COLOR[p["kind"]])
                if p["released"]:
                    g.path([(s(m), y - 10), (s(m), y + 10)], INK, 1.8)
            n = m
        require(n == b["operations"], "timeline reconciliation")
    g.path([(x0, 651), (xlim, 651)], EDGE, 1)
    g.txt(
        (x0 + xlim) / 2, 686, "每板高层操作的累计次数，短竖线为该件释放后的换件位置", 19, SUB, 400, "middle"
    )
    g.save("action_path")


def map_pair(seed, contact, first):
    g = Canvas(970, 585)
    book = load(ROOT / f"seed{seed}/score.json")
    with np.load(ROOT / f"seed{seed}/audit.npz") as au:
        origin = au["origin"]
        U = au["R"]
    points = [p for p in contact if p["seed"] == seed and p["added"]]
    for x0, sub, group in (
        (20, "首次释放前", [p for p in points if p["step"] < first]),
        (515, "回合结束时", points),
    ):
        y0 = 66
        w = 432
        g.txt(x0, 34, f"{sub}　{len(group)} 点", 23, INK, 600)

        def to_svg(q):
            q = np.asarray(q)
            return np.c_[x0 + q[:, 0] / 164.5 * w, y0 + w - q[:, 1] / 164.5 * w]

        # Apply the recorded mounting transform to every nominal CAD target.
        edge = to_svg(
            np.array([[0, 0], [164.5, 0], [164.5, 164.5], [0, 164.5]]) @ U[:2, :2].T
            + origin[:2]
            - BOARD[:2]
        )
        g.path(edge, SUB, 2.2, LIGHT, close=True)
        for cut in X_CUTS[1:3]:
            g.path(to_svg([[cut, 0], [cut, 164.5]]), EDGE, 1.5, dash="6 4")
        for cut in Y_CUTS[1:3]:
            g.path(to_svg([[0, cut], [164.5, cut]]), EDGE, 1.5, dash="6 4")
        with np.load(ASSETS / "plant.npz") as data:
            for k, t in enumerate(CAT):
                R = U @ data[f"{k}_rotation"]
                c = origin + U @ np.r_[data[f"{k}_centre"], 0.0]
                for loop in t.holes:
                    g.path(to_svg(loop @ R[:2, :2].T + c[:2] - BOARD[:2]), "#8297a4", 2.4, PNG, close=True)
                cid = int(data[f"{k}_cell"])
                pos = to_svg([[X_CUTS[cid % 3] + 5, Y_CUTS[3 - cid // 3] - 10]])[0]
                g.txt(*pos, str(cid + 1), 17, SUB, 500)
        for p in group:
            x, y = to_svg([np.asarray(p["estimate_mm"])[:2] - BOARD[:2]])[0]
            g.dot(x, y, 5.2, COLOR[p["held"]])
        g.txt(
            x0,
            y0 + w + 34,
            "各格点数　" + "  ".join(str(sum(p["cell"] == j for p in group)) for j in range(9)),
            18,
            SUB,
            500,
        )
    require(len(points) == book["retained"], "scatter input")
    for i, k in enumerate(ORDER_IDS):
        x = 25 + i * 106
        g.dot(x, 566, 7, COLOR[k])
        g.txt(x + 12, 573, NAME[k], 17, INK)
    g.save("map_pair")


def support_errors(cc):
    g = Canvas(970, 394)
    points = [c for c in cc if c["added"]]
    allsets = [("孔缘水平误差", TEAL, "rim_mm"), ("紧凑参考三维误差", BLUE, "compact_3d_mm")]
    datasets = [np.sort([p[k] for p in points if p[k] is not None]) for _, _, k in allsets]
    max95 = max(np.quantile(v, 0.99) for v in datasets)
    end = max(0.4, np.ceil(max95 * 2) / 2)

    def x(v):
        return 90 + v / end * 812

    def y(v):
        return 312 - v * 235

    for i, (l, c, k) in enumerate(allsets):
        x0 = 85 + 410 * i
        g.path([(x0, 26), (x0 + 40, 26)], c, 4)
        g.txt(x0 + 55, 33, f"{l}　n = {len(datasets[i]):,}", 20, INK, 500)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        g.txt(73, y(v) + 6, f"{v * 100:.0f}%", 18, SUB, 400, "end")
        g.path([(x(0), y(v)), (x(end), y(v))], EDGE, 1.3)
    for v in np.linspace(0, end, 6):
        g.txt(x(v), 342, f"{v:.2f}", 18, SUB, 400, "middle")
    for (l, c, k), a in zip(allsets, datasets):
        # Empirical step distribution. Include zero-height ends over the plotted range.
        cum = [(x(0), y(0))]
        for i, v in enumerate(a):
            if v > end:
                break
            cum.extend([(x(v), y(i / len(a))), (x(v), y((i + 1) / len(a)))])
        cum.append((x(end), cum[-1][1]))
        g.path(cum, c, 3)
        for q in (0.5, 0.95):
            v = np.quantile(a, q)
            g.dot(x(v), y(q), 5, c)
    g.txt((x(end) + x(0)) / 2, 384, "误差上限（mm）", 19, SUB, 500, "middle")
    g.save("contact_error")


def example_coverage(fine):
    """Illustrate recovery on a previously empty cell, irrespective of board score."""
    starts = [a for a in fine if not a["prior_starts"] and a["new_start"]]
    return next((a for a in starts if a["seed"] == 22), starts[0])


def finer_sites(contact):
    fine = rows(DIR / "coverage.csv")
    start = example_coverage(fine)
    seed, cell = start["seed"], start["station"] - 1
    before = [
        a for a in fine if a["seed"] == seed and a["station"] == cell + 1 and a["step"] <= start["step"]
    ]
    actions = [
        a
        for a in rows(DIR / "actions.csv")
        if a["seed"] == seed and a["cell"] == cell and a["scope"] != "assembly"
    ]
    coarse = [a for a in actions if a["step"] < before[0]["step"] and a["scope"] == "global"]
    added = [p for p in contact if p["seed"] == seed and p["cell"] == cell and p["added"]]
    lo, hi = bounds(cell)
    with np.load(ROOT / f"seed{seed}/audit.npz") as audit, np.load(ASSETS / "plant.npz") as data:
        U = audit["R"]
        k = next(k for k in range(9) if int(data[f"{k}_cell"]) == cell)
        R = U @ data[f"{k}_rotation"]
        ctr = audit["origin"][:2] - BOARD[:2] + U[:2, :2] @ data[f"{k}_centre"]
        loops = [p @ R[:2, :2].T + ctr for p in CAT[k].holes]
    g = Canvas(970, 440)
    scale = 283.0 / max(hi - lo)
    for i, caption in enumerate(
        (f"原网格　{len(coarse)} 次", f"补探至第 {start['step']} 步", f"最终入图　{len(added)} 点")
    ):
        cx = 162 + i * 323
        g.txt(cx, 30, caption, 22, INK, 600, "middle")

        def place(xy):
            return (np.asarray(xy) - (lo + hi) / 2) * [scale, -scale] + [cx, 199.0]

        x0, y0 = place([lo[0], hi[1]])
        g.rect(x0, y0, scale * (hi[0] - lo[0]), scale * (hi[1] - lo[1]), LIGHT, EDGE, 1.7)
        for loop in loops:
            g.path(place(loop), SUB, 1.8, PNG, close=True)
        if i < 2:
            for a in coarse:
                x, y = place([a["x_mm"], a["y_mm"]])
                g.rect(x - 4.1, y - 4.1, 8.2, 8.2, BLUE)
        if i == 1:
            for a in before:
                x, y = place(a["xy_mm"])
                g.dot(x, y, 4.7, ORANGE)
            x, y = place(start["xy_mm"])
            g.dot(x, y, 10.1, TEAL)
            g.dot(x, y, 4.0, PNG)
        if i == 2:
            for p in added:
                x, y = place(np.asarray(p["estimate_mm"])[:2] - BOARD[:2])
                g.dot(x, y, 5.9, TEAL)
    g.rect(35, 367, 11, 11, BLUE)
    g.txt(59, 381, "原全局起点", 18)
    g.dot(244, 373, 6, ORANGE)
    g.txt(262, 381, "新增起点", 18)
    g.dot(454, 373, 10, TEAL)
    g.dot(454, 373, 4, PNG)
    g.txt(475, 381, "首次取得自由采样", 18)
    g.dot(765, 373, 6, TEAL)
    g.txt(783, 381, "合格孔缘点", 18)
    g.txt(
        485,
        423,
        f"第 {cell + 1} 工位　/　视野 {hi[0] - lo[0]:g} × {hi[1] - lo[1]:g} mm　/　灰色孔轮廓仅供离线复核",
        18,
        SUB,
        400,
        "middle",
    )
    g.save("finer_sites")


def frame(g, x0, y0, w, h, tlim, ylim, xgrid, ygrid, ylabel, xlabel="", vlines=(), unit=""):
    def xf(x):
        return x0 + w * (x - tlim[0]) / (tlim[1] - tlim[0])

    def yf(y):
        return y0 + h - h * (y - ylim[0]) / (ylim[1] - ylim[0])

    g.txt(x0, y0 - 20, ylabel, 20, INK, 600)
    for gy in ygrid:
        g.path([(x0, yf(gy)), (x0 + w, yf(gy))], EDGE, 1.2)
        g.txt(x0 - 17, yf(gy) + 6, f"{gy:g}" + unit, 18, SUB, 400, "end")
    for gx in xgrid:
        g.txt(xf(gx), y0 + h + 27, f"{gx:g}", 18, SUB, 400, "middle")
        g.path([(xf(gx), y0 + h), (xf(gx), y0 + h + 5)], SUB, 1)
    for xv, label in vlines:
        g.path([(xf(xv), y0 - 1), (xf(xv), y0 + h)], "#8398a4", 1.8, dash="6 5")
        if label:
            g.txt(xf(xv), y0 - 18, label, 18, SUB, 500, "middle")
    if xlabel:
        g.txt(x0 + w / 2, y0 + h + 69, xlabel, 19, SUB, 400, "middle")
    return xf, yf


def draw_line(g, xf, yf, t, v, col, weight=3, dash="none"):
    ok = np.isfinite(v)
    for a in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
        if len(a) > 1:
            g.path(list(zip(xf(t[a]), yf(v[a]))), col, weight, dash=dash)


def sensor_window(seed, k, lo, hi):
    d = ROOT / f"seed{seed}"
    with np.load(d / "telemetry.npz") as te, np.load(d / "audit.npz") as au:
        stamp = te["stamp"]
        valid = (stamp >= lo - 1e-8) & (stamp <= hi + 1e-8)
        t = stamp[valid]
        p = te["p"][valid]
        R = te["R"][valid]
        F = te["force"][valid]
        require(np.array_equal(au["stamp"][:-1][valid], t), "alignment")
        actual = au["poses"][:-1][valid, k].astype(float)
        Hu = actual[:, :3] * 1000
        Ru = Rotation.from_quat(actual[:, 3:]).as_matrix()
        ref = au["origin"][2]
        ac = au["active_manifold"]
        t_hit = ac[
            (ac[:, 0] >= lo - 1e-6) & (ac[:, 0] <= hi + 1e-6) & (ac[:, 5] == k) & (ac[:, 4] <= 0.003), 0
        ]
        plane = load(d / "status.json")["plane"]
        rim = CAT[k].rim.T
        de = plane - p[:, 2, None] - R[:, 2] @ rim
        da = ref - Hu[:, 2, None] - Ru[:, 2] @ rim
    return t, F, de, da, np.unique(t_hit)


def example_seed(boards):
    valid = [b["seed"] for b in boards if b["complete"]]
    return 29 if 29 in valid else valid[0]


def example_trace():
    entries = rows(DIR / "unload_examples.csv")
    return [r for r in entries if r["reason"] == "return_stall"] or [r for r in entries if r["added"]]


def withdrawal():
    v = example_trace()
    t = np.array([r["tick"] * 0.02 for r in v])
    stop = t[-1]
    proof = next(r["tick"] * 0.02 for r in v if r["proof"])
    g = Canvas(970, 600)

    def plot(y0, label, curves, unit):
        a = np.array([[z[k] for z in v] for k, _, _ in curves])
        lo = np.floor(min(0, a.min()) * 10) / 10
        hi = np.ceil(a.max() * 10) / 10
        if hi - lo < 0.1:
            hi = lo + 0.1
        inc = 0.1 if hi - lo <= 0.61 else 0.2 if hi - lo <= 1.21 else 0.4
        yt = np.round(np.arange(lo, hi + 0.001, inc), 3)
        x, y = frame(
            g,
            99,
            y0,
            807,
            164,
            (0, stop),
            (lo, hi),
            np.arange(0, stop + 0.001, 0.2 if stop < 2.2 else 0.4),
            yt,
            "",
            vlines=[(proof, "")],
        )
        g.txt(16, y0 - 48, f"{label}（{unit}）", 20, INK, 600)
        g.path([(x(0), y(0)), (x(stop), y(0))], SUB, 1.3)
        for j, (key, name, col) in enumerate(curves):
            xx = 365 + j * 260
            style = "none" if j == 0 else "7 4"
            g.path([(xx, y0 - 53), (xx + 42, y0 - 53)], col, 3, dash=style)
            g.txt(xx + 50, y0 - 47, name, 18, INK, 500)
            draw_line(g, x, y, t, a[j], col, 3, style)
            g.dot(x(proof), y(np.interp(proof, t, a[j])), 4.5, col)
        if y0 < 160:
            g.txt(x(proof), y0 - 11, "分离确认", 17, SUB, 500, "middle")

    plot(
        84,
        "沿回退方向位移",
        [("hand_back_mm", "刚随夹爪的参考点", BLUE), ("material_back_mm", "材料点估计", TEAL)],
        "mm",
    )
    plot(374, "双指标记估计反力", [("norm_N", "合力", TEAL), ("opposing_N", "原扫向投影", ORANGE)], "N")
    g.txt(495, 594, "相对卸载前末拍的时间（s）", 19, SUB, 500, "middle")
    g.save("withdrawal")


def seating(attempts, seed):
    a = next(e for e in attempts if e["seed"] == seed and e["kind"] == 7 and e["accepted"])
    t, F, de, da, hits = sensor_window(seed, 7, a["start"], a["end"])
    u = t - a["start"]
    stop = u[-1]
    g = Canvas(970, 643)
    x0 = 96
    w = 815
    xt = np.arange(0, stop + 0.001, 2)
    v = [
        (a[l] - a["start"], lab) for l, lab in [("entry", "入孔"), ("contact", "初座"), ("repeat", "复座")]
    ]
    x, y = frame(g, x0, 94, w, 195, (0, stop), (-2, 21), xt, [0, 5, 10, 15, 20], "", vlines=v)
    g.txt(8, 26, "最浅轴端深度（mm）", 20, INK, 600)
    g.path([(x(0), y(1.65)), (x(stop), y(1.65))], ORANGE, 1.8, dash="8 6")
    draw_line(g, x, y, u, de.min(1), TEAL, 4)
    draw_line(g, x, y, u, da.min(1), BLUE, 2.6, dash="7 5")
    for at, lab in v:
        g.dot(x(at), y(np.interp(at, u, da.min(1))), 5.4, ORANGE)
    for xx, label, co, style in [(400, "触觉估计", TEAL, "none"), (663, "离线重放", BLUE, "8 4")]:
        g.path([(xx, 21), (xx + 44, 21)], co, 3, dash=style)
        g.txt(xx + 54, 28, label, 18, INK)
    ymin = -0.2
    ymax = max(0.8, np.ceil(np.nanmax(np.abs(F)) * 5) / 5)
    x, y = frame(
        g,
        x0,
        383,
        w,
        177,
        (0, stop),
        (ymin, ymax),
        xt,
        np.arange(ymin, ymax + 0.001, 0.2 if ymax < 1.1 else 0.4),
        "指垫反力（N）",
        "相对试装开始时间（s）",
        vlines=[(a, "") for a, _ in v],
    )
    draw_line(g, x, y, u, F[:, 2], TEAL, 3)
    draw_line(g, x, y, u, np.linalg.norm(F[:, :2], axis=1), ORANGE, 2.3)
    for xx, label, co in [(400, "轴向分量", TEAL), (663, "侧向幅值", ORANGE)]:
        g.path([(xx, 356), (xx + 44, 356)], co, 3)
        g.txt(xx + 54, 363, label, 18, INK)
    g.save("seating")


def main():
    boards, parts, contact, attempts = [
        rows(DIR / f"{key}.csv") for key in ["boards", "parts", "contacts", "attempts"]
    ]
    require(len(boards) == 20, "incomplete batch")
    matrix(boards, parts)
    timeline(boards, parts)
    seed = example_seed(boards)
    map_pair(seed, contact, next(b["first_release_step"] for b in boards if b["seed"] == seed))
    support_errors(contact)
    finer_sites(contact)
    withdrawal()
    seating(attempts, seed)


if __name__ == "__main__":
    main()
