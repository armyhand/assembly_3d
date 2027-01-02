"""Print-only diagrams from the public grip and tool geometry. No scene query."""

from html import escape
from pathlib import Path

import numpy as np

from blind.geometry import catalogue
from blind.policy import ORDER

OUT = Path(__file__).parent / "figures"
INK = "#122f40"
SUB = "#496677"
TEAL = "#006c68"
PALE = "#d7efea"
ORANGE = "#b45727"
LIGHT = "#f1f5f7"
EDGE = "#b8cbd3"


class Canvas:
    def __init__(self, w, h):
        self.arr = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Noto Sans CJK SC, sans-serif" fill="{INK}">'
        ]

    def rect(self, x, y, w, h, fill, border="none", s=1):
        self.arr.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{border}" stroke-width="{s}"/>'
        )

    def txt(self, x, y, msg, n=19, c=INK, b=400, a="start"):
        self.arr.append(
            f'<text x="{x}" y="{y}" text-anchor="{a}" font-weight="{b}" font-size="{n}" fill="{c}">{escape(str(msg))}</text>'
        )

    def path(self, pts, c=SUB, s=2, fill="none", dash="none", close=False):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.arr.append(
            f'<path d="M {p} {"Z" if close else ""}" fill="{fill}" stroke="{c}" stroke-width="{s}" stroke-dasharray="{dash}" stroke-linejoin="round"/>'
        )

    def dot(self, x, y, r=3, c=ORANGE):
        self.arr.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def arrow(self, x, y, x1, y1, c=TEAL, s=2):
        self.path([(x, y), (x1, y1)], c, s)
        u = np.array([x1 - x, y1 - y])
        u = u / np.linalg.norm(u)
        v = np.array([u[1], -u[0]])
        p = np.array([x1, y1])
        self.path([p, p - u * 10 + v * 5, p - u * 10 - v * 5], c, 0, c, close=True)

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}.svg").write_text("\n".join(self.arr + ["</svg>"]) + "\n")


def tools():
    q = Canvas(1000, 268)
    cat = {t.stem: t for t in catalogue()}
    q.rect(0, 0, 1000, 268, LIGHT)
    q.txt(23, 36, "料盘取件顺序", 21, TEAL, 700)
    q.txt(976, 36, "同尺度轴端截面  /  9 件 · 12 轴", 18, SUB, 500, "end")
    q.arrow(35, 81, 966, 81, EDGE)
    for i, name in enumerate(ORDER):
        t = cat[name]
        cx = 65 + 109 * i
        cy = 161
        q.dot(cx, 81, 20, "#ffffff")
        q.txt(cx, 88, f"{i + 1:02d}", 18, SUB, 600, "middle")
        for p in t.tips:
            q.path(
                p * [2.03, -2.03] + [cx, cy],
                TEAL if i < 2 else SUB,
                2,
                PALE if i < 2 else "#dde7ed",
                close=True,
            )
        q.txt(
            cx,
            238,
            ["星形", "AO 异形", "五边形", "三圆轴", "方圆双轴", "L 形", "六边形", "圆角矩形", "椭圆"][i],
            18,
            INK,
            500,
            "middle",
        )
    q.save("tools")


def grip():
    c = Canvas(1000, 453)
    c.rect(0, 0, 1000, 453, LIGHT)
    c.txt(26, 38, "A　夹持截面", 21, TEAL, 700)
    c.txt(526, 38, "B　同一柄的双侧材料点", 21, TEAL, 700)
    c.path([(498, 22), (498, 432)], EDGE, 1)
    c.rect(65, 316, 360, 87, "#d0dde4")
    c.rect(158, 315, 174, 90, LIGHT)
    c.rect(168, 316, 154, 87, PALE, TEAL, 2)
    c.rect(142, 291, 206, 25, TEAL)
    c.rect(215, 141, 60, 150, PALE, TEAL, 2)
    for x in [115, 296]:
        c.rect(x + 9, 69, 62, 116, "#526e80")
        c.rect(x, 153, 79, 128, "#335266")
    for x in [194, 275]:
        c.rect(x, 156, 21, 122, "#6bc6b6")
        for k in range(10):
            c.dot(x + 10.5, 162 + k * 12, 2.65, TEAL)
    c.arrow(41, 219, 107, 219)
    c.arrow(450, 219, 384, 219)
    c.dot(245, 216, 5, ORANGE)
    c.txt(236, 199, "H", 19, ORANGE, 600)
    c.txt(245, 111, "手柄", 18, INK, 500, "middle")
    c.txt(85, 303, "轴肩", 18)
    c.txt(81, 367, "面板", 18)
    c.txt(245, 368, "插销", 19, TEAL, 600, "middle")
    c.txt(245, 435, "落座示意，孔隙放大显示", 17, SUB, 400, "middle")
    for i in range(2):
        x = 538 + i * 227
        c.rect(x, 91, 197, 197, "#deeeec", TEAL)
        for r in range(20):
            for k in range(20):
                c.dot(x + 8 + r * 9.5, 99 + k * 9.5, 2.45, TEAL)
        c.txt(x + 98, 74, ["左指垫", "右指垫"][i], 17, SUB, 500, "middle")
    c.txt(750, 325, "每侧 20 × 20　 /　间距 1.2 mm", 19, INK, 600, "middle")
    c.txt(750, 363, "内部光路重建每个标记的三维位移", 18, SUB, 400, "middle")
    c.txt(750, 395, "两指配准后与七轴正运动学合成", 18, SUB, 400, "middle")
    c.save("grip")


def flow():
    c = Canvas(1000, 515)
    c.rect(0, 0, 1000, 515, LIGHT)
    c.txt(29, 40, "一件在手，全局探索、局部探索与试装在每轮竞争", 22, INK, 700)

    def node(x, y, w, title, desc, hot=False):
        c.rect(x, y, w, 82, PALE if hot else "#ffffff", TEAL if hot else EDGE, 1.4)
        c.txt(x + w / 2, y + 34, title, 20, TEAL if hot else INK, 700, "middle")
        c.txt(x + w / 2, y + 63, desc, 17, SUB, 400, "middle")

    node(30, 82, 253, "按库存取件", "去皮、重力基准、触高")
    node(374, 82, 252, "三项效用仲裁", "先筛选可执行动作", True)
    node(717, 82, 253, "试装当前件", "入孔、落座、复座")
    node(374, 237, 252, "全局或局部探索", "当前插销作探头")
    node(30, 237, 253, "更新触觉地图", "卸载后解算，拒绝歧义")
    node(717, 237, 253, "松爪后撤回", "锁定工位，加入占用", True)
    c.arrow(283, 123, 374, 123)
    c.arrow(626, 123, 717, 123)
    c.arrow(500, 164, 500, 237)
    c.txt(515, 204, "探索胜出", 17)
    c.txt(671, 108, "试装胜出", 16, INK, 500, "middle")
    c.arrow(374, 278, 283, 278)
    c.arrow(844, 164, 844, 237)
    c.path([(156, 237), (156, 199), (413, 199)], TEAL)
    c.arrow(413, 199, 413, 164)
    c.txt(251, 187, "重算后验", 16, SUB, 500)
    c.path([(755, 164), (755, 200), (601, 200)], ORANGE)
    c.arrow(601, 200, 601, 164, ORANGE)
    c.txt(679, 188, "浅堵后撤回", 16, ORANGE, 600, "middle")
    c.path([(844, 319), (844, 362), (14, 362), (14, 123)], TEAL)
    c.arrow(14, 123, 30, 123)
    c.txt(500, 349, "仍有待装件，继承地图并换件", 18, TEAL, 600, "middle")
    c.rect(31, 395, 939, 89, "#e1e9ee")
    c.txt(54, 429, "结束条件", 19, INK, 700)
    c.txt(178, 429, "九件均完成，末次撤回后静置，再由独立记录核查十二根轴。", 18)
    c.txt(54, 464, "保护条件", 19, ORANGE, 700)
    c.txt(178, 464, "失去夹持、深部卡滞、无法确认卸载或找不到安全动作，停止发新目标。", 18)
    c.save("flow")


if __name__ == "__main__":
    tools()
    grip()
    flow()
