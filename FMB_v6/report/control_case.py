"""Substitute measurements for one illustrative decision on an actual recorded board."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import BOARD, catalogue, rz
from blind.heading import footprint
from blind.policy import Match
from report.diagrams import EDGE, INK, LIGHT, ORANGE, PALE, SUB, TEAL, Canvas
from report.direction_diagrams import parameter_table

HERE = Path(__file__).resolve().parent


def forecast_example(events):
    """Only the preceding fit and measured event are used, with no scoring data."""
    rows = [e for e in events if e["event"] == "probe" and e["action"]["cell"] >= 0]
    old, new = rows[3:5]
    m = Match(**old["match"])
    a = new["action"]
    heading = a["heading"]
    proof = heading["footprint"]
    assert m.kind == proof["forecast_kind"] == 4 and m.n == proof["prior_count"] == 4
    assert new["decision"]["step"] == 5 and new["decision"]["held"] == 7
    assert new["added"] and new["initial"] == "free" and proof["clear_at_mm"] == 0
    assert all(r["added"] and r["action"]["cell"] == m.cell for r in rows[:5])
    hole = catalogue()[m.kind].holes[0] @ rz(m.pose[2])[:2, :2].T + m.pose[:2]
    d = np.asarray(a["direction"])
    s = np.asarray(a["start"])
    Q = np.stack([d, [-d[1], d[0]]])
    contacts = np.array([r["result"]["point"][:2] for r in rows[:5]]) - BOARD[:2]
    crossing = proof["first_exit_mm"]
    point = (contacts[-1] - s) @ Q.T
    g = Canvas(1000, 397)
    g.rect(0, 0, 1000, 397, LIGHT)
    g.rect(12, 12, 452, 373, "white")
    g.rect(476, 12, 512, 373, "white")
    g.txt(30, 45, "下探前　/　第 4 步后的椭圆孔假设", 21, INK, 700)
    g.txt(494, 45, "沿运动方向展开　/　第 5 步", 21, INK, 700)

    def plan(x):
        return (x - m.pose[:2]) * [9.3, -9.3] + [238, 203]

    def zoom(x):
        return np.asarray(x) * [48, -48] + [593, 200]

    g.path(plan(hole), SUB, 2, PALE, close=True)
    for p in contacts[:4]:
        g.dot(*plan(p), 7.5, TEAL)
    g.dot(*plan(s), 5.5, INK)
    g.arrow(*plan(s), *plan(s + crossing * d), ORANGE, 3.8)
    g.txt(237, 369, "绿色为已入图点，箭头为候选路径", 18, SUB, 500, "middle")
    # The detailed view uses the same length scale on both axes. The
    # projected section is drawn as its support hull for readability.
    g.arr.append('<clipPath id="focus"><rect x="484" y="62" width="496" height="274"/></clipPath>')
    g.arr.append('<g clip-path="url(#focus)">')
    g.path(zoom((hole - s) @ Q.T), SUB, 2.2, PALE, close=True)
    cap = footprint(7)
    boundary = cap[ConvexHull(cap).vertices]
    g.path(zoom(boundary), TEAL, 2, "#b2dfd6", close=True)
    g.path(zoom(boundary + [crossing, 0]), ORANGE, 2.4, "#ffdebc", close=True)
    g.path([zoom([-2.0, 0]), zoom([7.7, 0])], EDGE, 1.2, "none", "4 4")
    g.arrow(*zoom([0, 0]), *zoom([crossing, 0]), INK, 2.8)
    g.dot(*zoom([0, 0]), 5.6, INK)
    g.dot(*zoom(point), 7, ORANGE)
    g.arr.append("</g>")
    g.txt(713, 172, f"{crossing:.2f} mm", 19, INK, 600, "middle")
    g.txt(586, 366, "起始截面", 18, TEAL, 600, "middle")
    g.txt(842, 366, "预报截面与估计支点", 18, ORANGE, 600, "middle")
    g.save("forecast")
    return (
        f"种子 22 的第 {m.cell + 1} 工位已有四个点，轮廓残差第 85 百分位为 {m.q85:.3f} mm，"
        f"置信度 {m.confidence:.3f}。第 5 步仍持星形件，选择 {heading['deg']:.1f}° 的局部射线。"
        f"短滑排名第 {heading['rank']}，预计从起点即可浅入，在 {crossing:.2f} mm 首次越界，"
        f"入射对齐度 {proof['incidence']:.3f}，可用行程 {a['travel']:.2f} mm。"
        f"实际 N1 直接通过，N3 指令前进 {new['travelled_mm']:.3f} mm。"
        f"经偏转、估计和卸载，孔缘点相对起点的主轴投影为 {point[0]:.3f} mm。"
        "前两项是截面预报与运动指令，最后一项才来自接触估计。"
    )


def example(seed, events):
    trial = [e for e in events if e["event"] == "trial"]
    chosen = [e["decision"] for e in events if e["event"] == "choice"]
    released = [e for e in events if e["event"] == "released"]
    d, x, r = chosen[0], trial[0], released[0]
    entry = x["prediction"]["local_entry"]
    n = d["step"]
    ready = d["ready"]
    cell = d["cell"] + 1
    assert d["held"] == 7 and x["success"] and n == r["explored_with_held"] + 1
    context = ",".join(map(str, r["observed"]))
    a = released[1]
    return f"""### 例子 · 种子 {seed} 的首次换件

前 {n - 1} 次探索后，有 {ready} 个工位达到匹配要求。第 {n} 步的全局和局部效用分别为 {d["global_u"]:.3f}、{d["local_u"]:.3f}。试装成功概率估计为 {d["probability"]:.3f}，二元互信息为 {d["binary_mi"]:.3f}，试装效用为 {d["trial_u"]:.3f}。可达性和后续通道检查通过，控制器在第 {cell} 工位试装星形销。

统一高度的连续四拍条件在第 {entry["first_nominal"]} 个观测成立。第 {entry["first_confirmed"]} 个观测通过局部复核，最近四拍的保守最浅深度为 {entry["confirmed_four_low_mm"]:.3f} mm。经过复座、开爪和撤回，控制器在 {r["stamp"]:.3f} s 登记释放。此时九个工位的入图点数为 `[{context}]`，还有 {r["observed"].count(0)} 个工位没有任何入图点。

随后抓取 AO 件，复核同次握持的板高，在先前地图上继续探索 {a["explored_with_held"]} 次，于 {a["stamp"]:.3f} s 登记第二次释放。这里的时刻按仿真时钟计。"""


def write(root, seed=29):
    file = Path(root) / f"seed{seed}" / "events.jsonl"
    ev = [json.loads(l) for l in file.read_text(encoding="utf-8").splitlines()]
    ray = (Path(root) / "seed22" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    doc = (HERE / "control.template.md").read_text(encoding="utf-8")
    (HERE / "control.md").write_text(
        doc.replace("@@FEATURE_TABLE@@", parameter_table())
        .replace("@@CASE@@", example(seed, ev))
        .replace("@@FORECAST@@", forecast_example(list(map(json.loads, ray)))),
        encoding="utf-8",
    )


if __name__ == "__main__":
    import sys

    write(sys.argv[1])
