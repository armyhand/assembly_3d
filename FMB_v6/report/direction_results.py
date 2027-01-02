"""Directed-search report pages from the same twenty scored boards."""

import json
from collections import Counter

import numpy as np

from blind.corridor import vertical_certificate
from blind.feature import DEPTH
from blind.policy import ORDER
from report.charts import BLUE, ROOT, draw_line, frame, sensor_window
from report.diagrams import INK, LIGHT, ORANGE, SUB, TEAL, Canvas
from report.direction_diagrams import CN, TOOL
from report.layout import table
from tools.v6_evidence import rows
from tools.v6_results import load, require, stats


def fmt(a, n=2):
    return f"{a:.{n}f}" if a is not None else "—"


def pct(a, b):
    return f"{a / b:.1%}" if b else "—"


def tool_chart(by):
    c = Canvas(990, 487)
    c.rect(0, 0, 990, 487, "#ffffff")
    for j, w in enumerate(["在手件", "前版", "本轮", "减少", "前版 / 本轮入图数"]):
        c.txt([14, 175, 265, 355, 508][j], 30, w, 19, INK, 600, "start" if not j else "middle")
    c.txt(790, 30, "每个入图点的探测次数", 19, INK, 600, "middle")
    scale = max(
        n[k] for n in by.values() for k in ("old_per_point", "current_per_point") if n[k] is not None
    )
    for i, t in enumerate(ORDER):
        y = 66 + i * 43
        rec = by[t]
        if i % 2 == 0:
            c.rect(0, y - 19, 990, 40, LIGHT)
        c.txt(14, y + 7, CN[t], 19, INK, 500)
        for xx, k in zip([175, 265, 355], ["old_probes", "current_probes", "saved"]):
            c.txt(
                xx,
                y + 7,
                f"{rec[k]:,}",
                19,
                TEAL if k == "current_probes" else ORANGE if rec[k] < 0 else SUB,
                600 if k == "current_probes" else 400,
                "middle",
            )
        c.txt(508, y + 7, f"{rec['old_kept']}  /  {rec['current_kept']}", 19, SUB, 400, "middle")
        for j, k in enumerate(["old_per_point", "current_per_point"]):
            v = rec[k]
            x = 630
            yy = y - 9 + 17 * j
            col = [BLUE, TEAL][j]
            length = (v or 0) * 274 / scale
            c.rect(x, yy - 5, length, 10, col)
            c.txt(x + length + 9, yy + 6, fmt(v, 2), 16, col, 600)
    for x, label, col in [(648, "前版", BLUE), (798, "本轮", TEAL)]:
        c.rect(x, 458, 22, 10, col)
        c.txt(x + 33, 469, label, 18, SUB)
    c.txt(14, 469, "减少量为前版减本轮，负值表示探测增多。", 17, SUB)
    c.save("cost_by_tool")


def episode(v, directed):
    # Prefer a traceable example with initial surface load, contact recovery
    # and a single continuous N3. No case enters the controller via this path.
    options = [
        r
        for r in directed
        if r["initial"] == "plane" and r["entry_qualified"] and r["added"] and r["n1_descents"] == 1
    ]
    opts = sorted(options, key=lambda r: (r["seed"] != 22, r["step"] != 7, -r["entry_mm"]))
    row = opts[0]
    seed = row["seed"]
    folder = ROOT / f"seed{seed}"
    ev = next(
        x
        for x in map(json.loads, (folder / "events.jsonl").read_text().splitlines())
        if x["num"] == row["event"]
    )
    et = ev["entry"]
    start = et["start_s"]
    wall = ev["bracket"][-1]
    end = ev["support"]["ts"][-1]
    at = et["end_s"] - start
    with np.load(folder / "telemetry.npz") as data:
        phase = data["phases"][data["phase"]]
        stamp = data["stamp"]
        j = np.searchsorted(stamp, start)
        i = j
        while phase[i - 1] == "N1":
            i -= 1
    t, force, depth, gt, _ = sensor_window(seed, ev["decision"]["held"], stamp[i], end)
    dt = t - start
    d = depth.max(1)
    g = gt.max(1)
    xy = np.linalg.norm(force[:, :2], axis=1)
    fig = Canvas(990, 627)
    lo = dt[0]
    hi = dt[-1]
    left = 94
    right = 955
    change = [0, at, ev["support"]["ts"][2] - start]
    mark = [(h, None) for h in change]
    labels = ["N1 下探", "贴板认证", "N3 寻壁", "N4 偏转"]
    starts = [lo] + change + [hi]

    def X(t):
        return left + (t - lo) * (right - left) / (hi - lo)

    for j, label in enumerate(labels):
        x0, x1 = X(starts[j]), X(starts[j + 1])
        color = [SUB, TEAL, BLUE, ORANGE][j]
        fig.rect(x0, 9, x1 - x0 - 1, 34, color)
        fig.txt((x0 + x1) / 2, 33, label, 17, "white", 500, "middle")
    for xx, txt, col, dash in [
        (372, "标记估计", TEAL, "none"),
        (551, "离线物理", ORANGE, "6 4"),
        (746, "认证门槛 0.48", SUB, "3 5"),
    ]:
        fig.path([(xx, 80), (xx + 39, 80)], col, 3, dash=dash)
        fig.txt(xx + 47, 86, txt, 17, col, 500)
    grid = np.arange(np.ceil(lo), hi, 1 if hi - lo < 13 else 2)
    x, y = frame(
        fig,
        left,
        109,
        right - left,
        167,
        (lo, hi),
        (-0.9, max(0.9, g.max() + 0.05, d.max() + 0.05)),
        grid,
        [-0.8, -0.4, 0, 0.4, 0.8],
        "最低点深度 / mm",
        vlines=mark,
    )
    draw_line(fig, x, y, dt, d, TEAL, 3.7)
    draw_line(fig, x, y, dt, g, ORANGE, 2.5, "7 5")
    fig.path([(left, y(0.48)), (right, y(0.48))], SUB, 1.9, dash="3 5")
    for xx, txt, col in [(489, "轴向反力", BLUE), (690, "水平反力模长", ORANGE)]:
        fig.path([(xx, 343), (xx + 39, 343)], col, 3)
        fig.txt(xx + 47, 349, txt, 17, col, 500)
    lim = max(0.4, np.ceil(force.max() * 10) / 10, np.ceil(xy.max() * 10) / 10)
    low = min(-0.1, np.floor(force[:, 2].min() * 10) / 10)
    x, y = frame(
        fig,
        left,
        371,
        right - left,
        164,
        (lo, hi),
        (low, lim),
        grid,
        np.round(np.arange(low, lim + 0.04, 0.1 if lim - low <= 0.61 else 0.2), 2),
        "标记反力估计 / N",
        "相对认证起始时刻的时间（s）",
        mark,
    )
    draw_line(fig, x, y, dt, force[:, 2], BLUE, 2.2)
    draw_line(fig, x, y, dt, xy, ORANGE, 2.1)
    fig.save("entry_episode")
    v["example_lead"] = (
        f"种子 {seed} 第 {row['step']} 步。{CN[row['tool']]}件按 {row['heading_deg']:g}° 方向探测第 {row['station']} 格，起初接触实料。将首次 N1 结束的 {start:.3f} s 记为零时刻。"
    )
    v["example_trace"] = (
        f"初判时用标记测得最低点深度 {et['initial_depth_mm']:.3f} mm。随后沿主轴前进 {et['travel_mm']:.3f} mm，经过 {at:.2f} s、{et['ticks']} 拍，以连续四拍低载通过认证。末拍估计深度 {row['final_depth_mm']:.3f} mm，离线物理深度 {row['physical_depth_entry_mm']:.3f} mm。"
    )
    v["example_post"] = (
        f"开始 N3 时清除了触板区间。距认证完成 {wall - et['end_s']:.3f} s 后出现新的孔壁触发，末三拍水平中位反力模长为 {row['preload_lateral_N']:.3f} N。完成偏转及卸载，在 {ev['end_stamp']:.3f} s 结束本次探测。孔缘点经拟合与去重后写图。"
    )
    v["example_source"] = (
        f"`seed{seed}/events.jsonl` 事件 {row['event']}，同板 `telemetry.npz` 与 `audit.npz`"
    )


def comparison(v, folder):
    rec = load(folder / "recovery.json")
    old = load(folder / "previous_summary.json")
    current = rec["current_summary"]
    pair = rec["paired"]
    both = rec["both_complete"]
    p = rows(folder / "recovery.csv")
    before = old["counts"]
    after = current["counts"]
    v["success_change"] = (
        f"前版同号板通过 {old['complete']}/20，本轮通过 {sum(r['current_complete'] for r in p)}/20。"
    )
    v["saving_head"] = (
        f"探测从 {before['probes']:,} 次变为 {after['probes']:,} 次，减少 {pair['fraction_saved']:.1%}。每个入图点平均需 {rec['per_point_after']:.2f} 次，前版为 {rec['per_point_before']:.2f} 次。"
    )
    v["comparison_lead"] = (
        v["saving_head"]
        + f"两次交付的入图点分别为 {before['kept']:,}、{after['kept']:,} 个。单点成本按总探测数除以总入图点数计算，减少 {rec['per_point_saving']:.1%}。"
    )
    v["paired_table"] = table(
        ["种子", "前版探测", "本轮探测", "减少", "降幅", "本轮入图", "次 / 点", "本轮 min"],
        [
            [
                r["seed"],
                r["old_probes"],
                r["current_probes"],
                r["saved"],
                f"{r['fraction_saved']:.1%}",
                r["current_kept"],
                fmt(r["current_per_point"]),
                f"{r['current_elapsed_s'] / 60:.1f}",
            ]
            for r in p
        ],
    )
    v["comparison_scope"] = (
        f"{pair['reduced']} 板探测减少，{pair['equal']} 板持平，{len(pair['increased'])} 板增加。逐板降幅中位数为 {pair['median_fraction_saved']:.1%}。"
        + (
            f"剔除提前停机对工作量的影响，两次都完成的 {both['n']} 板从 {both['old_probes']:,} 次降至 {both['current_probes']:,} 次，减少 {both['fraction_saved']:.1%}。"
            if both["n"] < len(p)
            else "两次均通过整板判据，降幅不来自提前停机。"
        )
    )
    tools = {r["tool"]: r for r in rows(folder / "recovery_tools.csv")}
    tool_chart(tools)
    a = max(tools.values(), key=lambda x: x["saved"])
    b = tools["trible"]
    v["tool_lead"] = (
        f"减少量最大的是{CN[a['tool']]}件，合计减少 {a['saved']:,} 次。未用于探索或没有入图点时，单点成本留空。"
    )
    v["trible_result"] = (
        f"三圆轴由 {b['old_probes']:,} 次探测、{b['old_kept']} 个点变为 {b['current_probes']:,} 次、{b['current_kept']} 个点。每次探测实际入图的比例由 {pct(b['old_kept'], b['old_probes'])} 变为 {pct(b['current_kept'], b['current_probes'])}。初次装入星形件以后，本轮还有 {sum(r['current_after_first'] for r in p):,} 次探索。"
    )
    v["n1_saving"] = (
        f"长横扫可能要重新采集空载基准。把这些额外下探也逐次计入，闭合工位动作内的 N1 从 {before['physical_n1']:,} 次变为 {after['physical_n1']:,} 次，减少 {rec['n1_saving']:.1%}。不含外缘定高和正式试装的实料测高。"
    )
    v["paired_time"] = (
        f"计入全部 20 板，单板模拟时长中位数由 {old['elapsed_stats']['median'] / 60:.1f} min 变为 {current['elapsed_stats']['median'] / 60:.1f} min。两次均通过的板合计模拟时间降幅为 {both['simulated_time_saved']:.1%}。认证段也占用时间，动作数的降幅不等于耗时降幅。"
    )


def distribution(items):
    a = []
    for label, values, digits in items:
        d = stats(values)
        a.append([label, d["n"]] + [fmt(d.get(k), digits) for k in ("minimum", "median", "p95", "maximum")])
    return table(["指标", "数量", "最小", "中位", "P95", "最大"], a)


def enrich(folder, boards, scans):
    v = {}
    comparison(v, folder)
    d = rows(folder / "directed.csv")
    s = load(folder / "directed.json")
    t = s["total"]
    e = s["entry_results"]
    guard = load(folder / "guards.json")
    f = guard["flank"]
    prev = load(folder / "previous_summary.json")["counts"]
    require(sum(b["probes"] for b in boards) == len(scans) == len(d) == t["probes"], "directed count")
    require(
        [(r["seed"], r["step"], r["added"], r["scan"], r["n4_frames"] > 0) for r in scans]
        == [(r["seed"], r["step"], r["added"], r["scan"], r["pivot"]) for r in d],
        "inconsistent probe disposition",
    )
    require(t["scanned"] == t["probes"] - t["entry"] + t["qualified"], "entry accounting")
    v["entry_lead"] = (
        f"已闭合动作中，{t['entry']:,} 次首次下探未直接通过，其中 {t['qualified']:,} 次继续到 N3，最终新增 {t['recovered']:,} 个孔缘点，占全部入图点的 {pct(t['recovered'], t['kept'])}。"
    )
    if guard["interrupted_entries"]:
        v["entry_lead"] += f"另有 {len(guard['interrupted_entries'])} 次认证因硬保护未闭合。"
    v["n1_routes"] = table(
        ["N1 初判", "动作数", "转认证", "认证通过", "进入 N3", "进入 N4", "入图", "入图率"],
        [
            [label]
            + [
                s["by_initial"].get(k, {}).get(h, 0)
                for h in ("probes", "entry", "qualified", "scanned", "pivots", "kept")
            ]
            + [pct(s["by_initial"].get(k, {}).get("kept"), s["by_initial"].get(k, {}).get("probes"))]
            for k, label in [
                ("free", "直接"),
                ("plane", "触板"),
                ("obstructed_descent", "受阻"),
                ("shallow", "过浅"),
            ]
        ],
    )
    v["certification_table"] = table(
        ["认证结果", "次数", "占全部认证", "后续入图"],
        [
            [
                label,
                e.get(k, 0),
                pct(e.get(k, 0), t["entry"]),
                sum(r["added"] for r in d if r["entry_reason"] == k),
            ]
            for k, label in [
                ("depth_confirmed", "四拍通过"),
                ("entry_boundary", "走完许可范围"),
                ("entry_overload", "载荷保护"),
                ("entry_grip_or_clearance", "握持或净空保护"),
                ("entry_guard", "时效或停滞保护"),
            ]
        ],
    )
    dr = s["drops"]
    changes = s["direction_checks"]
    v["entry_body"] = (
        f"认证累计走过 {t['entry_mm'] / 1000:.3f} m，耗时 {t['entry_s'] / 60:.1f} min。通过认证的动作中，主轴移距中位数 {dr['entry_mm']['median']:.2f} mm，估计深度中位数 {dr['final_depth_mm']['median']:.3f} mm。按事后物理姿态复查连续四拍，最浅值为 {dr['min_four_physical_depth_mm']['minimum']:.3f} mm。"
    )
    v["direction_body"] = (
        f"{len(d):,} 次探测均使用 16 向集合，其中 {changes['locked']:,} 次为局部目标锁向，{len(d) - changes['locked']:,} 次为全局选向。按短滑预报排序，得分相同时优先与参考方向对齐，{changes['first_rank']:,} 次选中第一顺位。"
    )
    forecast = s["forecast"]
    branch = [
        ("没有足够后验", "unscreened_regular"),
        ("通过截面筛选", "screened"),
        ("原网格重新选择", "retry"),
        ("耗尽后细分网格", "finer"),
    ]
    require(
        all(
            sum(forecast[key][field] for _, key in branch) == t[field]
            for field in ("probes", "scanned", "kept")
        ),
        "incomplete accounting for footprint screening",
    )
    v["forecast_table"] = table(
        ["实际选中的动作", "执行", "经认证", "进 N3", "进 N4", "写图", "告警"],
        [
            [name]
            + [forecast[key][field] for field in ("probes", "entry", "scanned", "pivots", "kept", "alerts")]
            for name, key in branch
        ],
    )
    m = forecast["multi"]
    v["forecast_note"] = (
        f"有截面预报的动作中，多轴件占 {m['probes']} 次，最终写图 {m['kept']} 次。"
        "这些动作已有较多孔缘证据。各行面对的几何、持件、已装障碍和信息量不同，不能由行间差异推算单条规则的贡献。"
    )
    swept = [x for x in d if x["forecast"]]
    onsets = [x for x in swept if x["wall_onset"]]
    delta = [x["wall_along_mm"] - x["first_exit_mm"] for x in onsets]
    v["forecast_accuracy"] = distribution(
        [
            (name, [x[field] for x in swept], 2)
            for name, field in [
                ("预测可容纳的移距 / mm", "clear_at_mm"),
                ("预测首次出界移距 / mm", "first_exit_mm"),
                ("预检行程余量 / mm", "forecast_spare_mm"),
                ("入射对齐度", "incidence"),
            ]
        ]
        + [("首触与预报的沿程绝对差 / mm", np.abs(delta), 3)]
    )
    v["forecast_compare"] = (
        f"有预报的 {len(swept)} 次动作中，{len(onsets)} 次记录 N3 触发区间。"
        f"其中 {sum(x < 0 for x in delta)} 次在预计出界移距之前触发，{sum(x >= 0 for x in delta)} 次在该位置或之后触发。"
        "沿程取收到首触反馈时的主轴指令，受 0.75 mm 预测离散、横向让位、触发载荷和一拍延迟影响。它不能代替三维触点误差。"
    )
    v["height_summary"] = (
        f"换件后共确认 {guard['height']['verified']} 次实料高度，其中 {guard['height']['extended']} 次使用扩展角点或方向。"
        f"相对全板高度的最大绝对差为 {guard['height']['max_abs_error_mm']:.3f} mm。"
    )
    v["collapse_summary"] = (
        f"三圆轴预载骤降保护触发 {guard['round_cluster']['collapse']} 次，"
        f"对应 N4 合计 {guard['round_cluster']['collapse_n4_frames']} 拍，入图 {guard['round_cluster']['collapse_kept']} 次。"
    )
    v["entry_limit"] = (
        f"通过认证后仍有 {t['qualified'] - t['recovered']} 次没有入图。确认可寻壁只说明最低点的浅入状态。此处新增数量按实际路径追踪，无法判定若中途撤回会需要多少补探。"
    )
    episode(v, d)
    z = [x for x in d if x["scan"]]
    g = [x for x in d if x["added"]]
    v["scan_lead"] = (
        f"{len(z):,} 次工位动作进入 N3，其中 {t['pivots']:,} 次转入偏转，{t['accepted']:,} 次得到合格支点，{len(g):,} 次最终写图。N3 写图比例 {pct(len(g), len(z))}。"
    )
    v["scan_table"] = distribution(
        [
            ("指令高度最大偏差 / mm", [x["z_command_error_mm"] for x in z], 8),
            ("横向指令最大偏移 / mm", [x["side_command_mm"] for x in z], 3),
            ("最低点物理深度极差 / mm", [x["physical_span_mm"] for x in z], 3),
            ("最低点最小物理深度 / mm", [x["min_physical_depth_mm"] for x in z], 3),
        ]
    )
    v["preload_table"] = distribution(
        [
            ("水平中位反力模长 / N", [x["preload_lateral_N"] for x in g], 3),
            ("最大力向量偏差 / N", [x["preload_variation_N"] for x in g], 3),
            ("反力与来向对齐度", [x["alignment"] for x in g], 3),
        ]
    )
    n = Counter(x["preload_contacts"] for x in g)
    v["preload_note"] = (
        f"入图窗口中，{n[3]:,} 个窗口的三拍都有符合分离量条件的接触记录，{n[2]} 个有两拍，{n[1]} 个有一拍，{n[0]} 个没有。三拍均有支撑报告只说明采样时存在接触，紧凑单点和沿壁误差另见第 12 页。"
    )
    discarded = [x for x in z if not x["added"]]
    r = Counter(x["outcome"] for x in discarded)
    v["preload_veto"] = (
        f"有 {len(discarded)} 次 N3 动作没有写图，包括 {r['no_free_prefix_or_transient']} 次缺乏自由前缀或反力短暂，{r['no_wall']} 次空扫，{r['short_flank']} 次多轴支撑不足及 {r['pivot_unload']} 次偏转中失载。有效点的稳定性有筛选条件，不能外推到每一次物理触碰。"
    )
    v["cap_lead"] = (
        f"独立重放在 {len(d):,} 个闭合工位动作中检出 {s['below_clearance']} 个动作的非探测区、肩部或夹爪净空小于 1.28 mm。所有动作中非探测区最低 {s['physical']['physical_gap_mm']['minimum']:.3f} mm。"
    )
    info = []
    for name in ORDER:
        k = TOOL[name].kind
        a = [x for x in d if x["tool"] == name]

        def low(key):
            return fmt(min((x[key] for x in a if x[key] is not None), default=None), 3)

        info.append(
            [
                CN[name],
                len(a),
                fmt(vertical_certificate(k) - DEPTH, 3),
                low("physical_gap_mm"),
                low("other_shaft_mm"),
                low("min_shoulder_mm"),
                low("min_gripper_mm"),
                sum(x["outside_contacts"] for x in a),
            ]
        )
    v["cap_table"] = table(["在手件", "次数", "下界", "重放最低", "其余轴", "肩部", "夹爪", "区外点"], info)
    v["physical_contacts"] = (
        f"以板与在手件的接触报告为证，按分离量 ≤0.003 mm 筛得 {s['reported_points']:,} 个流形样本。反变换到手柄系，与固定区的退距 7.5 mm 和向上 4 mm 比较，超出边界加 0.05 mm 报告容差的共 {s['outside']:,} 个。该容差只用于流形位置归类，不改变净空下限。"
    )
    v["flank_effect"] = (
        f"多轴件预载末三拍复核由前版 {prev['flank_checks']} 次变为 {f['checked']} 次。局部轴端余量不足的否决由 {prev['flank_vetoes']} 次变为 {f['vetoed']} 次，占各自复核数的 {pct(prev['flank_vetoes'], prev['flank_checks'])}、{pct(f['vetoed'], f['checked'])}。区外净空衡量避碰距离，局部轴端余量衡量支点沿轴侧的支撑长度。区外净空充分时，局部支撑仍可能不足。"
    )
    v["cap_limit"] = (
        "姿态和板面流形按 50 Hz 对齐。板面接触的计数无法排除相邻采样间的瞬时接触。销销和机械臂刚体干涉另按 1 kHz 全物理步接触报告核查。"
    )
    return v
