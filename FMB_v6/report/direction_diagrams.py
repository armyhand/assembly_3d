"""Draw the actual 9 CAD sections, bounded search logic and a tilted tip."""

import numpy as np
from scipy.spatial import ConvexHull

from blind.corridor import vertical_certificate
from blind.feature import CAP_BACK, CAP_UP, DEPTH, clip, feature
from blind.geometry import catalogue, rz
from blind.policy import ORDER
from report.diagrams import EDGE, INK, LIGHT, ORANGE, PALE, SUB, TEAL, Canvas

TOOL = {t.stem: t for t in catalogue()}
CN = dict(
    zip(ORDER, ["星形", "AO 异形", "五边形", "三圆轴", "方圆双轴", "L 形", "六边形", "圆角矩形", "椭圆"])
)


def feature_chart():
    g = Canvas(1000, 478)
    g.rect(0, 0, 1000, 478, LIGHT)
    for i, name in enumerate(ORDER):
        x = 10 + (i % 3) * 330
        y = 10 + (i // 3) * 156
        t = TOOL[name]
        f = feature(t.kind)
        a = rz(-np.deg2rad(f.angle))[0]
        cx = np.array([x + 84, y + 73])
        scale = np.array([2.31, -2.31])
        g.rect(x, y, 319, 145, "white")
        for p in t.tips:
            h = np.c_[p - t.h[:2], np.full(len(p), -t.h[2])]
            g.path(h[:, :2] * scale + cx, SUB, 1.8, "#e1eaef", close=True)
            if np.min((f.tip - h) @ a) < CAP_BACK:
                cap = clip(h, (f.tip - h) @ a, CAP_BACK)[0]
                cap = cap[ConvexHull(cap[:, :2]).vertices, :2]
                g.path(cap * scale + cx, ORANGE, 1.8, "#ffdebc", close=True)
        point = f.tip[:2] * scale + cx
        g.dot(*point, 4, ORANGE)
        g.arrow(*(point - a[:2] * scale * 13), *(point + a[:2] * scale * 6.8), TEAL, 3.8)
        g.txt(x + 166, y + 37, f"{i + 1:02d}   {CN[name]}", 20, INK, 700)
        g.txt(x + 166, y + 68, f"方位  {f.angle}°", 17, TEAL, 600)
        g.txt(x + 166, y + 94, f"倾角  {np.rad2deg(f.tilt):.2f}°", 17, SUB)
        g.txt(x + 166, y + 120, f"顶点  {f.index}", 17, SUB)
    g.save("features")


def geometry_chart():
    g = Canvas(1000, 356)
    g.rect(0, 0, 1000, 356, LIGHT)
    t = TOOL["trible"]
    f = feature(t.kind)
    g.txt(24, 36, "三圆轴  /  沿运动方向剖视", 22, INK, 700)
    g.txt(974, 35, "单位 mm  ·  轴体上段截短", 18, SUB, 500, "end")

    # Foot separation is shown at CAD scale. The hole walls are schematic.
    def draw(v):
        a = (v - f.tip) @ f.Q.T
        return np.c_[675 + a[:, 0] * 14, 293 - (a[:, 2] - DEPTH) * 14]

    g.rect(12, 293, 522, 53, "#bfced7")
    g.rect(711, 293, 277, 53, "#bfced7")
    g.path([(20, 293), (980, 293)], SUB, 1.5, "none", "7 5")
    for p in list(t.tips)[::-1]:
        h = np.c_[p - t.h[:2], np.full(len(p), -t.h[2])]
        v = np.vstack([h, h + [0, 0, 4.0]])
        z = draw(v)
        g.path(z[ConvexHull(z).vertices], TEAL, 2, PALE, close=True)
    h = np.vstack([f.tip, f.tip + [0, 0, CAP_UP]])
    cut = h - rz(-np.deg2rad(f.angle))[0] * CAP_BACK
    planar = draw(np.vstack([h, cut[::-1]]))
    g.path(planar, ORANGE, 2, "#ffdebc", close=True)
    g.dot(*planar[0], 5, ORANGE)
    g.arrow(654, 117, 775, 117, TEAL, 4)
    g.txt(714, 100, "寻壁方向", 18, TEAL, 600, "middle")
    g.txt(33, 258, "其余两轴的最低点", 19, INK, 600)
    g.txt(33, 282, f"名义净空 {f.other_shaft - DEPTH:.2f} mm", 18, SUB)
    g.txt(780, 211, "预选探测区", 19, ORANGE, 700)
    g.path([(770, 204), (722, 204), (662, 253)], ORANGE, 2)
    g.txt(780, 248, "下探 0.64 mm", 18, INK)
    g.path([(770, 243), (740, 243), (680, 304)], INK, 1.5)
    g.txt(889, 327, "板面", 18, INK, 500, "middle")
    g.txt(620, 338, "开口", 18, SUB, 500, "middle")
    g.save("clearance")


def transitions():
    g = Canvas(1000, 380)
    g.rect(0, 0, 1000, 380, LIGHT)

    def stage(x, y, w, label, sub, active=False):
        g.rect(x, y, w, 82, PALE if active else "#fff", TEAL if active else EDGE, 1.6)
        for offset, n, msg, c in [(31, 20, label, TEAL if active else INK), (62, 17, sub, SUB)]:
            g.txt(x + w / 2, y + offset, msg, n, c, 600 if n == 20 else 400, "middle")

    stage(18, 30, 188, "N1 前选方向", "对尖、倾斜、预检")
    stage(270, 30, 170, "N1 下探", "保持四拍")
    stage(565, 30, 178, "N3 寻壁", "定高、横向柔顺", True)
    stage(811, 30, 170, "N4 偏转", "验证并估计")
    for a, b in [(206, 270), (440, 565), (743, 811)]:
        g.arrow(a, 71, b, 71, TEAL, 2.4)
    g.txt(502, 59, "直接浅入", 17, TEAL, 600, "middle")
    stage(245, 191, 432, "独立浅入认证  ·  ENTRY_SEARCH", "沿原方向贴板搜索，停稳后连续确认四拍", True)
    g.arrow(350, 112, 350, 191, TEAL, 2.5)
    g.txt(334, 158, "触板、受阻、过浅", 18, INK, 500, "end")
    g.arrow(645, 191, 645, 112, TEAL, 2.5)
    g.txt(628, 156, "认证通过", 18, TEAL, 600, "end")
    stage(773, 191, 208, "受控卸载", "核对回弹与净空")
    g.arrow(677, 232, 773, 232, ORANGE, 2.5)
    g.txt(725, 218, "边界", 17, ORANGE, 600, "middle")
    g.arrow(897, 112, 897, 191, TEAL, 2.5)
    g.path([(738, 112), (738, 154), (801, 154)], ORANGE, 2)
    g.arrow(801, 154, 801, 191, ORANGE, 2)
    g.txt(750, 143, "空扫", 16, ORANGE, 600)
    g.rect(18, 307, 963, 53, "#e0e9ed")
    g.txt(
        37,
        340,
        "过载、滑移、净空不足或参考过期会中断探测。无法安全卸载时停止整板，不提交可疑支点。",
        18,
        INK,
        500,
    )
    g.save("transitions")


def parameter_table():
    from report.layout import table

    info = []
    for name in ORDER:
        t = TOOL[name]
        f = feature(t.kind)
        info.append(
            [
                CN[name],
                f"{f.angle}°",
                f"{f.tilt:.3f}",
                f"{f.width:.2f}",
                f"{f.gap - DEPTH:.3f}",
                f"{vertical_certificate(t.kind) - DEPTH:.3f}",
                f"{f.other_shaft - DEPTH:.3f}" if f.other_shaft is not None else None,
            ]
        )
    return table(["在手件", "方位", "倾角 / rad", "半宽", "名义净空", "保守下界", "其余轴"], info)


if __name__ == "__main__":
    for func in [feature_chart, geometry_chart, transitions]:
        func()
