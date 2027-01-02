"""Substitute measurements for one illustrative decision on an actual recorded board."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
    doc = (HERE / "control.template.md").read_text(encoding="utf-8")
    (HERE / "control.md").write_text(doc.replace("@@CASE@@", example(seed, ev)), encoding="utf-8")


if __name__ == "__main__":
    import sys

    write(sys.argv[1])
