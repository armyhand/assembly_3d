"""Derive tables and narrative counts for one frozen roster. No physical or policy runs."""

from collections import Counter

import numpy as np

from report.charts import DIR, NAME, NAMES, example_coverage, example_seed, example_trace
from report.layout import HERE, table
from report.video_index import make as video_index
from tools.v6_evidence import rows
from tools.v6_results import ORDER_IDS, SEEDS, load, require, stats


def pct(k, n):
    if n and 0 < k / n < 0.0005:
        return "<0.1%"
    return f"{k / n:.1%}" if n else "—"


def fmt(v, n=3):
    return f"{v:.{n}f}" if v is not None else "—"


def numbers(a):
    return "、".join(map(str, a)) or "无"


def short_why(b):
    if b["complete"]:
        return "通过" if b["strict"] else "通过，未过加严"
    a = (b["error"] or "").split(": ")[-1]
    if not a:
        if b["pairs"]:
            return "刚体干涉"
        if b["accepted"] < 9:
            return "留置未通过"
        if b["located"] < 9:
            return "定位未通过"
        return "误报"
    for key, label in [
        ("no verified separation", "分离超时"),
        ("marker distribution not restored", "标记分布未恢复"),
        ("no safe tactile unloading direction", "无安全卸载方向"),
        ("exceeded reserve for elastic withdrawal", "卸载行程受限"),
        ("repeated load on checked lift", "低位重复接触"),
        ("recontact beyond low lift", "抬升时再接触"),
        ("probe binding on vertical withdrawal", "卸载保护越限"),
        ("return reversed before tip separation", "退让反向受载"),
        ("insufficient bilateral inliers", "双指配准内点不足"),
        ("action budget exhausted", "耗尽操作预算"),
        ("per-piece attempt limit", "达到试装上限"),
        ("fixed-order access blocked", "装配通道受限"),
        ("no untried physical spiral point", "无可用螺旋点"),
        ("no safe informative probe", "无可执行动作"),
        ("new reaction during direction correction", "纠偏再受力"),
        ("tip did not separate", "纠偏未分离"),
        ("tip separation not verifiable", "分离未确认"),
        ("direction correction outside light envelope", "纠偏载荷越限"),
        ("no clear consistent same-grasp", "换件定高未通过"),
        ("no repeatable material-supported datum", "局部基准未通过"),
        ("no safe reference direction", "测高路径受限"),
        ("deep or ambiguous stop", "深插或复座疑义"),
        ("probe failed clearance", "卸载未确认"),
        ("release blocked", "未能松爪"),
        ("lost evidence during entry", "入孔确认中断"),
    ]:
        if key in b["error"]:
            return label
    return a[:40]


def distribution(spec):
    body = []
    for label, a in spec:
        z = stats(a)
        digits = 6 if any(s in label for s in ("肩面间隙", "最大漂移")) else 3
        body.append(
            [label, z["n"], *[fmt(z.get(key), digits) for key in ["minimum", "median", "p95", "maximum"]]]
        )
    return table(["指标", "样本数", "最小", "中位", "P95", "最大"], body)


def reason(e):
    return {
        "repeatable_shoulder": "肩面复座通过",
        "blocked_at_mouth": "孔口受阻",
        "partial_or_side_load": "局部进入或侧向受载",
        "no_shoulder": "未确认肩部",
        "premature_stop": "过早停止",
        "no_entry": "入口未确认",
        "inside_stall": "孔内停滞",
        "nonrepeatable_shoulder": "复座不一致",
        "side_load": "侧向受载",
    }.get(e, e)


def board_table(boards):
    return table(
        ["种子", "操作", "探测", "入图", "试装", "定位", "释放", "合格", "整板结局"],
        [
            [
                b["seed"],
                b["operations"],
                b["probes"],
                b["retained"],
                b["trials"],
                b["located"],
                b["released"],
                b["accepted"],
                short_why(b),
            ]
            for b in boards
        ],
    )


def first_table(boards):
    return table(
        ["种子", "首次释放步", "时刻 s", "访问格", "达标格", "零点格", "后探", "后增", "探头数"],
        [
            [
                b["seed"],
                b["first_release_step"],
                fmt(b["first_release_s"], 1),
                b["first_release_visited"],
                b["first_release_ready"],
                b["first_release_unseen"],
                b["after_first"] if b["released"] else None,
                b["after_added"] if b["released"] else None,
                b["tools"],
            ]
            for b in boards
        ],
    )


def tool_table(tools):
    return table(
        ["手持件", "取到", "作探头", "探测次数", "入图", "试装板", "试装次", "释放", "合格"],
        [
            [
                NAMES[i],
                *[
                    t[k]
                    for k in (
                        "picked",
                        "probed_boards",
                        "probes",
                        "retained",
                        "attempted_boards",
                        "trials",
                        "released",
                        "accepted",
                    )
                ],
            ]
            for i, t in enumerate(tools)
        ],
    )


def cell_table(st):
    body = []
    for cell in range(9):
        group = [x for x in st if x["cell"] == cell]
        k = group[0]["kind"]
        body.append(
            [
                cell + 1,
                NAME[k],
                sum(x["visits"] > 0 for x in group),
                sum(x["retained"] >= 8 for x in group),
                sum(len(x["measured_by"]) >= 2 for x in group),
                sum(x["visits"] for x in group),
                sum(x["retained"] for x in group),
                sum(x["submitted"] for x in group),
            ]
        )
    return table(["工位", "对应件", "访问板", "≥8 点板", "多探头板", "探测次数", "入图点", "提交板"], body)


def source_table(points):
    """Rows identify the held tool. Columns are the offline target, in stock order."""
    counts = Counter((c["held"], c["kind"]) for c in points)
    body = []
    for k in ORDER_IDS:
        line = [counts[k, j] for j in ORDER_IDS]
        body.append([NAME[k], *[f"**{n}**" if k == j else n for n, j in zip(line, ORDER_IDS)], sum(line)])
    totals = [sum(counts[k, j] for k in ORDER_IDS) for j in ORDER_IDS]
    require(sum(totals) == len(points), "unclassified map points")
    body.append(["合计", *totals, sum(totals)])
    return table(["探头", *NAMES, "合计"], body)


def failure_codes(boards, endpoints):
    result = []
    for b in boards:
        if b["complete"]:
            continue
        e = next(x for x in endpoints if x["seed"] == b["seed"])
        s = short_why(b)
        if s == "卸载保护越限":
            flags = []
            if e["fz_N"] is not None and e["fz_N"] < -0.75:
                flags.append("负向轴力")
            if e["norm_N"] is not None and e["norm_N"] > 2.6:
                flags.append("合力")
            if e["slip"] is not None and e["slip"] > 0.64:
                flags.append("滑移")
            stage = "卸载指令发出前" if e["last_feedback_phase"] != "UNLOAD" else "卸载中"
            s = stage + ("和".join(flags) + "越限" if flags else "保护停止")
        result.append((b["seed"], s))
    return result


def make():
    b, p, u, a, c, t, st, ep, pr = [
        rows(DIR / f"{key}.csv")
        for key in [
            "boards",
            "parts",
            "tools",
            "actions",
            "contacts",
            "attempts",
            "stations",
            "endpoints",
            "progress",
        ]
    ]
    sm = load(DIR / "summary.json")
    ds = rows(DIR / "decisions.csv")
    dc = sm["decisions"]
    guard = load(DIR / "guards.json")
    scans = rows(DIR / "probe_guards.csv")
    tt = sm["totals"]
    ok = sm["complete"]["k"]
    strict = sm["strict"]["k"]
    require(
        [q["seed"] for q in b] == list(SEEDS)
        and len(p) == len(st) == 180
        and len(c) == tt["probes"]
        and len(t) == tt["trials"],
        "incomplete roster",
    )
    require([q["kind"] for q in u] == ORDER_IDS, "inventory")
    pm = [q for q in p if q["map_cell"] is not None]
    placed = [q for q in p if q["released"]]
    accepted = [q for q in p if q["accepted"]]
    inmap = [q for q in c if q["added"]]
    ref = [q for q in inmap if q["compact"]]
    offered = [
        q for q in c if q["accepted"] and q["model"] == "point" and q["rank"] == 3 and q["type"] == "rim"
    ]
    ent = [q for q in t if q["entry_detected"]]
    trials = [q for q in a if q["scope"] == "assembly"]
    check = sm["complete"]
    ci = check["ci95"]
    picked = tt["picked"]
    releases = tt["released"]
    first = sm["first_releases"]
    require(
        len(ref) == tt["compact"]
        and len(inmap) == tt["retained"]
        and len(placed) == releases
        and len(accepted) == tt["accepted"],
        "source totals",
    )
    require(len(trials) == tt["trials_issued"], "trial start")
    # Sections are also written as standalone Markdown. Keep all denominators explicit.
    v = dict(
        ok=ok,
        strict=strict,
        finished=sm["finished"],
        pieces=len(accepted),
        located=tt["located"],
        axes=tt["axes"],
        rate=pct(ok, 20),
        ci=f"{ci[0]:.1%}–{ci[1]:.1%}",
        boards_table=board_table(b),
        first_table=first_table(b),
        tool_table=tool_table(u),
        station_table=cell_table(st),
    )
    v["headline"] = (
        f"修改后的策略在 {ok} 板完成了九件十二轴的连续装配。"
        if ok
        else "本批没有一板通过九件十二轴的整板验收。"
    )
    v["success_note"] = (
        "种子 10 至 29 均通过。"
        if ok == 20
        else f"通过种子为 {numbers(sm['successful_seeds'])}。" if ok else "没有通过的种子。"
    )
    why = failure_codes(b, ep)
    unfinished = tt["operations"] - len(c) - len(t)
    v["goal"] = "达到" if ok >= 19 else "未达到"
    v["finding"] = (
        f"整板通过率 {pct(ok, 20)}，{v['goal']}至少 19 板的目标。装入第一件后，{sm['continued_search']} 板还在继续探索。"
        + ("未通过的种子为 " + numbers(x[0] for x in why) + "。" if why else "")
    )
    v["table_note"] = (
        f"合计发起 {tt['operations']:,} 次操作，其中 {unfinished} 次未产生完整的探测或试装结果。单板合格件数中位数 {fmt(np.median([q['accepted'] for q in b]), 1)}，范围 {min(q['accepted'] for q in b)}–{max(q['accepted'] for q in b)}。"
    )
    v["path_note"] = (
        f"本批共 {tt['explore_issued']:,} 次工位探索指令和 {tt['trials_issued']} 次试装指令。单板使用过的探头数为 {min(z['tools'] for z in b)}–{max(z['tools'] for z in b)} 种。{sum(q['released'] and q['actions_issued'] == 0 for q in p)} 次握持在没有新增工位探测的情况下直接完成释放。每次仍需单独抓持标定和确认装配基准。"
    )
    completed = [row for row in b if row["complete"]]
    durs = [row for row in rows(DIR / "phase_budget.csv") if row["complete"]]
    stages = [
        ("handling", "取件、提离、去皮与重力基准"),
        ("clearance", "净空转移与换向"),
        ("probe", "参考采样、下探、偏转与撤回"),
        ("stationary", "规划、更新、拟合和测高等待"),
        ("gauging", "对位与孔口周围实料触高"),
        ("mating", "入孔、复座、松爪、撤回及终末静置"),
    ]
    costs = {k: [r["seconds"] / 60 for r in durs if r["group"] == k] for k, label in stages}
    elapsed = [(r["elapsed_s"] - 0.002) / 60 for r in completed]
    require(
        all(len(vs) == ok for vs in costs.values())
        and np.allclose(np.sum(list(costs.values()), axis=0), elapsed),
        "incomplete phase accounting",
    )
    v["time_intro"] = (
        f"在 {ok} 板通过整板验收的记录中，每板使用 {min(x['operations'] for x in completed)}–{max(x['operations'] for x in completed)} 次操作，"
        f"中位数 {np.median([x['operations'] for x in completed]):g} 次。"
        f"首末测量之间的仿真时间为 {min(elapsed):.1f}–{max(elapsed):.1f} min，中位数 {np.median(elapsed):.1f} min。"
    )
    v["time_table"] = table(
        ["反馈所属阶段", "最短 min", "中位 min", "最长 min", "合计占比"],
        [
            [
                name,
                fmt(min(costs[k]), 2),
                fmt(np.median(costs[k]), 2),
                fmt(max(costs[k]), 2),
                pct(sum(costs[k]), sum(elapsed)),
            ]
            for k, name in stages
        ],
    )
    v["time_note"] = (
        f"净空运动与探测两项合计占 {pct(sum(costs['clearance']) + sum(costs['probe']), sum(elapsed))}。"
        f"入孔至松爪、撤回及终末静置占 {pct(sum(costs['mating']), sum(elapsed))}。"
        "仿真时钟内的大部分时间用于获取触觉证据、进入和离开探测位置。"
    )
    longest = max(completed, key=lambda x: x["elapsed_s"])
    busiest = max((x for x in p if x["seed"] == longest["seed"]), key=lambda x: x["probes"])
    v["time_case"] = (
        f"通过板中用时最长的是种子 {longest['seed']}。它完成 {longest['probes']} 次工位探测，"
        f"其中 {busiest['probes']} 次手持{NAME[busiest['kind']]}件，"
        f"占该板探测次数的 {pct(busiest['probes'], longest['probes'])}。"
    )
    visited = [q["seed"] for q in b if q["first_release_visited"] == 9]
    unseen = [q["first_release_unseen"] for q in b if q["first_release_step"]]
    v["first_note"] = (
        f"不需要。放下星形件前，访问过九格的只有种子 {numbers(visited)}。各板仍有 "
        f"{min(unseen)}–{max(unseen)} 格没有入图点，"
        f"{sum(x['first_release_ready'] == 1 for x in b)} 板仅一格达标。"
        f"换件后 {sm['continued_search']} 板继续探索，{sm['continued_mapping']} 板有新增点。"
    )
    v["arbitration_note"] = (
        f"共 {len(ds):,} 条决策，{len(a):,} 条有完整事件，另 {dc['from_status_only']} 条从停止时的最后决策补齐。"
        "只读取当时记录的候选分数、优先级、预测成功概率和互信息，按 v6 三项效用公式逐步核对选项。"
    )
    require(len(ds) == dc["issued"] == tt["operations"], "different number of decisions")
    v["arb_table"] = table(
        ["所选动作", "发起", "全局与局部均可选", "已有留置件", "完整结果", "未闭合"],
        [
            [
                label,
                dc["issued_by_scope"][scope],
                sum(r["competing_probes"] for r in ds if r["scope"] == scope),
                sum(r["locked"] > 0 for r in ds if r["scope"] == scope),
                sum(r["scope"] == scope and r["outcome"] != "not_closed" for r in a),
                sum(r["scope"] == scope for r in ds)
                - sum(r["scope"] == scope and r["outcome"] != "not_closed" for r in a),
            ]
            for scope, label in (("global", "全局探索"), ("local", "局部探索"), ("assembly", "装配"))
        ],
    )
    v["trial_win"] = distribution(
        [
            (label, [x[key] for x in ds if x["scope"] == "assembly"])
            for key, label in (
                ("probability", "预测成功概率"),
                ("binary_mi", "二元互信息（nat）"),
                ("trial_u", "装配效用"),
                ("trial_margin", "领先较高探索效用的差值"),
            )
        ]
    )
    v["branch_note"] = (
        f"筛选前正装配效用出现 {dc['positive_unmasked']} 次。筛选后仍为正、却尚未超过探索效用的有 {dc['positive_unselected']} 次。最终选择装配 {len(trials)} 次，其中 {sum(x['ready'] == 1 for x in trials)} 次仅有一个候选工位达标。"
    )
    v["channel_note"] = (
        f"因物理筛选改变了装配效用的有 {dc['masked']} 次。{sum(x['evaluated_variants'] > 1 for x in trials)} 次试装比较了多个等效角度，{sum(x['probe_witnesses'] > 0 for x in trials)} 次为未识别格保留后续探测路线。工装、手持截面与可达性已经约束了候选生成，最终效用无法反映更早被剔除的全部方向。"
    )
    cov = guard["coverage"]
    require(cov["probes"] == sum(x["finer_site"] for x in a), "subdivision mismatch")
    v["coverage_note"] = (
        f"其中 {len(cov['boards'])} 板用到网格细分，共 {cov['probes']} 次，计入全局探索。"
        f"4 mm、2 mm 各 {cov['four_mm']}、{cov['two_mm']} 次，{cov['with_start']} 次形成局部起点，直接入图 {cov['added']} 点。"
    )
    fine = rows(DIR / "coverage.csv")
    require(len(fine) == cov["probes"], "finer-site event count")
    start = example_coverage(fine)
    seed, site = start["seed"], start["station"]
    group = [z for z in fine if z["seed"] == seed and z["station"] == site]
    target = next(z for z in p if z["seed"] == seed and z["cell"] == site - 1)
    saved = [z for z in inmap if z["seed"] == seed and z["cell"] == site - 1]
    require(
        target["released"] and len(target["support"]) == 3 and sum(target["support"]) == len(saved),
        "three-shaft example no longer matches recorded release",
    )
    v["finer_example"] = seed
    v["finer_station"] = site
    v["finer_intro"] = (
        f"种子 {seed} 的第 {site} 格在第 {group[0]['step'] - 1} 步结束时仍没有可供局部横扫的自由起点。"
        f"第 {group[0]['step']} 步开始细分。第 {start['step']} 步首次取得有效自由段，"
        f"该格补探共 {len(group)} 次，直接贡献 {sum(z['added'] for z in group)} 个孔缘点。"
    )
    v["finer_result"] = (
        f"第 {saved[-1]['step']} 步取得第 {len(saved)} 个点。三根轴分别有 {numbers(target['support'])} 个支撑点。"
        f"第 {target['match_step']} 步提交三圆件的最终匹配，共试装 {target['trials']} 次，随后释放。"
    )
    finer_rows = []
    for n in cov["boards"]:
        q = [z for z in fine if z["seed"] == n]
        finer_rows.append(
            [
                n,
                numbers(sorted({z["station"] for z in q})),
                q[0]["step"],
                len(q),
                sum(z["near_descent"] for z in q),
                sum(z["new_start"] for z in q),
                sum(z["added"] for z in q),
                sum(z["alert"] for z in q),
                next(z["accepted"] for z in b if z["seed"] == n),
            ]
        )
    v["finer_table"] = table(
        ["种子", "工位", "首次步", "补探", "受阻邻域", "有自由段", "入图", "告警", "合格件"],
        finer_rows,
    )
    # Show the distinction between local rim distances and the joint score.
    # Use the first retained point satisfying all three support counts in seed 11.
    w = next(
        z
        for z in inmap
        if z["seed"] == 11
        and z["cell"] == 7
        and z["after_kind"] == 8
        and z["after_n"] >= 8
        and min(z["after_support"]) >= 2
    )
    require(not w["after_accepted"] and w["after_loss"] >= 2.2 * w["after_n"], "joint loss example")
    passed = next(
        z
        for z in c
        if z["seed"] == w["seed"]
        and z["cell"] == w["cell"]
        and z["step"] > w["step"]
        and z["after_kind"] == w["after_kind"]
        and z["after_accepted"]
    )
    v["loss_example"] = (
        f"种子 11 第 {w['step']} 步，三轴已有 {numbers(w['after_support'])} 点支持，"
        f"轮廓残差第 85 百分位为 {w['after_q85']:.3f} mm。计入受力方向、自由空间与实料观测后，"
        f"每点平均损失为 {w['after_loss'] / w['after_n']:.2f}，超过 2.2。"
        f"到第 {passed['step']} 步积累 {passed['after_n']} 点，平均损失降至 "
        f"{passed['after_loss'] / passed['after_n']:.2f}，才通过匹配。"
    )
    example = example_seed(b)
    v["example"] = example
    sample = next(q for q in b if q["seed"] == example)
    pieces = [x for x in p if x["seed"] == example]
    first_try = next(r for r in trials if r["seed"] == example)
    v["example_start"] = (
        f"前 {first_try['step'] - 1} 次工位探测后，有 {first_try['ready']} 格达到门槛。第 {first_try['step']} 步全局、局部和装配效用分别为 {first_try['global_u']:.3f}、{first_try['local_u']:.3f}、{first_try['trial_u']:.3f}。控制器选择第 {first_try['cell'] + 1} 工位试装。"
    )
    v["example_map"] = (
        f"在 {sample['first_release_s']:.3f} s 登记第一次释放。此时九格合计 {sum(sample['first_release_points'])} 点，仍有 {sample['first_release_unseen']} 格没有入图点。换上 AO 件后又完成 {pieces[1]['probes']} 次工位探测，在第 {pieces[1]['match_step']} 步提交最终匹配。五边形与三圆件分别又探 {pieces[2]['probes']} 和 {pieces[3]['probes']} 次。"
    )
    v["example_note"] = (
        f"首次释放后又完成 {sample['after_first']} 次探测，新增 {sample['after_added']} 个孔缘点。整板共使用 {sample['tools']} 种插销作探头，最后 {sample['accepted']} 件留置合格。"
    )
    v["cross_note"] = (
        f"全部 {len(inmap):,} 个入图点中，星形件贡献 {u[0]['retained']:,} 点，换件后贡献 {tt['after_added']:,} 点（{pct(tt['after_added'], len(inmap))}）。有 {sum(len(z['measured_by']) >= 2 for z in st)} 个板上工位接受过多个探头的点。"
    )
    sources = sm["map_sources"]
    v["source_table"] = source_table(inmap)
    v["source_note"] = (
        f"共 {len(inmap):,} 个入图点。{sources['all_points_other_target']:,} 点"
        f"（{pct(sources['all_points_other_target'], len(inmap))}）落在其他插销的目标格。"
        "下表按库存顺序排列，行是采点时夹住的件，列是事后按 CAD 查到的目标件。粗体为两者相同的点数。"
    )
    count_matching = sum(x["map_from_current"] == 0 and x["actions_issued"] == 0 for x in pm)
    used = sources["current_points"] + sources["previous_points"]
    require(
        len(pm)
        == sources["submitted"]
        == sources["current_only"] + sources["combined"] + sources["previous_only"]
        and used == sum(x["contacts"] for x in pm),
        "submitted points and contact records disagree",
    )
    v["who_mapped"] = (
        f"只看真正提交试装的 {len(pm)} 个匹配，涉及 {used:,} 个孔缘点。"
        f"其中 {sources['previous_points']:,} 点由此前握持的件获得，{sources['current_points']:,} 点由当前件获得。"
        f"有 {len(inmap) - used:,} 点未计入这些最终匹配。多次试装时每件只计其最后一次提交。"
    )
    v["origin_table"] = table(
        ["提交时目标格的孔缘点来源", "匹配件数", "占已试装件"],
        [
            [title, sources[key], pct(sources[key], len(pm))]
            for key, title in (
                ("previous_only", "全部沿用此前插销取得的点"),
                ("combined", "此前插销与当前插销共同贡献"),
                ("current_only", "全部由当前插销取得"),
            )
        ],
    )
    carried = Counter(z["seed"] for z in pm if z["map_from_current"] == 0 and not z["actions_issued"])
    v["source_example"] = (
        f"完全沿用旧点的匹配中，{count_matching} 件在换件后没有新增工位探测。"
        + (
            f"种子 {carried.most_common(1)[0][0]} 有 {carried.most_common(1)[0][1]} 件属于这种情况。"
            if carried
            else ""
        )
        + "获取地图的工作可以跨件继承。每次换件后仍重新标定握持、复核板高，并独立确认入孔与复座。"
    )
    v["probe_note"] = (
        f"发起 {tt['explore_issued']:,} 次工位探索，{len(c):,} 次形成完整事件。其中全局 {tt['global_probes']:,} 次，局部 {tt['local_probes']:,} 次。外缘定高与每次试装的局部触高另算。"
    )
    labels = {
        "rim": "孔缘支撑",
        "plane": "板面实料",
        "no_wall": "未建立孔缘支撑",
        "obstructed_descent": "下降受阻",
        "support_line": "线支撑",
        "shallow": "浅入深度不足",
    }
    types = Counter(z["type"] for z in c)
    v["probe_table"] = table(
        ["探测结果", "次数", "占闭合探测", "撤回告警", "写入点数"],
        [
            [
                labels.get(k, k),
                n,
                pct(n, len(c)),
                sum(z["alert"] for z in c if z["type"] == k),
                sum(z["added"] for z in c if z["type"] == k),
            ]
            for k, n in types.most_common()
        ],
    )
    bins = Counter()
    for z in c:
        if z["added"]:
            tag = "通过全部检查并写入地图"
        elif z["alert"]:
            tag = "撤回告警，放弃该段"
        elif z["type"] != "rim":
            tag = "其余平面、受阻、浅入不足、扫空或线支撑"
        elif not (z["accepted"] and z["model"] == "point" and z["rank"] == 3):
            tag = "孔缘候选未通过估计器或秩检查"
        else:
            tag = "合格候选未通过地图去重或范围检查"
        bins[tag] += 1
    require(sum(bins.values()) == len(c), "point accounting")
    v["gates_table"] = table(
        ["按最终去向分组", "次数", "占闭合探测"], [[k, n, pct(n, len(c))] for k, n in bins.most_common()]
    )
    other = Counter(q["reason"] for q in c if not q["alert"] and q["type"] == "rim" and not q["accepted"])
    v["gates_note"] = (
        f"估计器给出 {len(offered):,} 个合格点候选，实际写图 {len(inmap):,} 个。没有触发撤回告警的孔缘段中，{sum(other.values())} 次未获估计器认可，其中 {other['not_on_held_cad']} 次的估计点偏离在手件截面。"
    )
    grav = Counter(x["gravity"] for x in inmap)
    v["refit_note"] = (
        f"其中 {grav['corrected']:,} 个入图点采用本次握持的重力校正，{len(inmap) - grav['corrected']} 个保留先前的合格估计。无法从这组数据单独量化重力校正的贡献。"
    )
    delta = max(ref, key=lambda z: z["compact_3d_mm"] - z["rim_mm"])
    v["tangent_note"] = (
        f"两项误差差值最大的例子是种子 {delta['seed']} 的第 {delta['event']} 号事件。估计点距孔缘 {delta['rim_mm']:.3f} mm，距紧凑三维参考 {delta['compact_3d_mm']:.3f} mm。最近孔缘距离无法完整描述沿边缘的定位偏差。"
    )
    worst = max(inmap, key=lambda z: z["rim_mm"])
    target = next(q for q in p if q["seed"] == worst["seed"] and q["cell"] == worst["cell"])
    v["outlier_note"] = (
        f"最大的孔缘距离出现在种子 {worst['seed']} 第 {worst['step']} 步，手持{NAME[worst['held']]}件探测第 {worst['cell'] + 1} 格，距离 {worst['rim_mm']:.3f} mm。该次触碰"
        + ("具有" if worst["compact"] else "缺少")
        + "紧凑三维参考。"
        + (
            f"该格最终以 {target['contacts']} 点提交匹配，位置误差 {target['map_error_mm']:.3f} mm。"
            if target["map_cell"] is not None
            else "该格未提交匹配。"
        )
    )
    v["contact_table"] = distribution(
        [
            (l, [q[k] for q in inmap])
            for l, k in [
                ("至孔缘的平面距离", "rim_mm"),
                ("含板高的孔缘距离", "rim3_mm"),
                ("至紧凑接触参考的三维距离", "compact_3d_mm"),
            ]
        ]
    )
    v["ref_note"] = (
        f"有 {sum(x['available'] for x in inmap):,} 个入图点可匹配到接触报告，{len(ref):,} 个满足紧凑条件，占入图点 {pct(len(ref), len(inmap))}。其余 {len(inmap) - len(ref):,} 点未参与三维参考误差计算。该子集偏向较稳定的接触，不能替代全部接触的精度。"
    )
    v["tool_errors"] = table(
        ["探头", "入图", "紧凑参考", "覆盖率", "孔缘 mm", "三维 mm", "告警次数"],
        [
            [
                NAMES[i],
                z["retained"],
                z["compact"],
                pct(z["compact"], z["retained"]),
                fmt(z["rim_median_mm"]),
                fmt(z["compact_median_mm"]),
                z["alerts"],
            ]
            for i, z in enumerate(u)
        ],
    )
    v["fit_table"] = distribution(
        [
            (l, [q[k] for q in pm])
            for l, k in [
                ("工位三维定位 mm", "map_error_mm"),
                ("平面定位 mm", "map_xy_mm"),
                ("偏航角 °", "map_angle_deg"),
            ]
        ]
    )
    v["map_note"] = (
        f"累计取到 {picked} 件，向试装提交过 {len(pm)} 个板件匹配，其中 {sum(z['located'] for z in pm)} 个定位合格。停止时其他格可能也曾通过匹配门槛，未提交的候选不进入上述统计。"
    )
    v["entry_note"] = (
        f"发起 {len(trials)} 次试装，{len(t)} 次有完整结果，{len(ent)} 次宣告入孔，{tt['seating_passes']} 次获得落座成功信号，最终登记 {releases} 次释放。"
    )
    centered = sum(q["order"] == 1 and q["spiral_index"] == 0 and q["accepted"] for q in t)
    retries = sum(z["order"] > 1 for z in t)
    v["retry_note"] = (
        f"{centered} 件在首次名义中心试装时获得落座信号。完整试装中有 {retries} 次重试，{sum(z['spiral_index'] > 0 for z in t)} 次使用偏移位置。另有 {len(p) - len(pm)} 件未提交试装。"
        + ("没有实测重试样本，无法推断堵塞后的恢复率。" if retries == 0 else "每次试装均消耗一次高层操作。")
    )
    v["attempt_table"] = table(
        ["试装结果", "次数", "已宣告入孔", "控制器接受", "首次试装"],
        [
            [
                reason(k),
                n,
                sum(q["entry_detected"] for q in t if q["reason"] == k),
                sum(q["accepted"] for q in t if q["reason"] == k),
                sum(q["order"] == 1 for q in t if q["reason"] == k),
            ]
            for k, n in Counter(q["reason"] for q in t).most_common()
        ],
    )
    preload = sum(z["preload_count"] > 0 for z in t)
    v["timing_note"] = (
        f"{sum(z['extra_ticks'] > 0 for z in ent)} 次入孔确认较名义基准推迟，最多 {max(z['extra_ticks'] for z in ent)} 拍。"
        + (f"{preload} 次试装使用了额外预压。" if preload else "没有试装触发额外预压。")
    )
    v["entry_table"] = distribution(
        [
            (l, [q[k] for q in t])
            for l, k in [
                ("入孔拍最浅深度 mm", "entry_low_mm"),
                ("入孔拍最小轮廓余隙 mm", "entry_edge_mm"),
                ("局部触高极差 mm", "spread_mm"),
                ("试装峰值估计合力 N", "peak_est_N"),
            ]
        ]
    )
    v["entry_outcome"] = (
        f"本批明显入孔误报 {tt['false_entries']}/{len(ent)}，明显落座误报 {tt['false_seats']}/{tt['seating_passes']}。{tt['strict_entries']}/{len(ent)} 次入口声明通过加严判据。"
    )
    z = next(q for q in t if q["seed"] == example and q["kind"] == 7 and q["accepted"])
    v["sample_start"] = fmt(z["start"])
    sample_part = next(q for q in placed if q["seed"] == example and q["kind"] == 7)
    v["sample_table"] = table(
        ["事件", "时刻 s", "证据"],
        [
            [
                "入孔",
                fmt(z["entry"]),
                f"第 {z['confirmation_tick']} 拍确认，离线最浅深度 {fmt(z['entry_low_mm'])} mm",
            ],
            ["初次支承", fmt(z["contact"]), "肩面检查通过，随后主动卸载"],
            ["复座确认", fmt(z["repeat"]), "返回同一落座深度区间"],
            [
                "登记释放",
                fmt(sample_part["released_s"]),
                f"撤回后继续观测 {fmt(sample_part['settle_s'], 1)} s",
            ],
        ],
    )
    v["sample_note"] = (
        f"本次入孔的全轮廓最小余隙为 {fmt(z['entry_edge_mm'])} mm，撤回完成后至终帧，最大肩面绝对间隙 {fmt(sample_part['shoulder_abs_mm'], 6)} mm。该间隙是刚体求解的几何值。"
    )
    v["retention_table"] = distribution(
        [
            (l, [q[k] for q in placed])
            for l, k in [
                ("释放时投影最小余隙 mm", "edge_release_mm"),
                ("终帧投影最小余隙 mm", "edge_final_mm"),
                ("最大绝对肩面间隙 mm", "shoulder_abs_mm"),
                ("最大轴端位置误差 mm", "max_error_mm"),
                ("最大对称等效角误差 °", "max_angle_deg"),
                ("相对终帧的最大漂移 mm", "max_drift_mm"),
                ("保持观察时长 s", "settle_s"),
                ("估计占用的水平偏差上界 mm", "occupancy_xy_bound_mm"),
            ]
        ]
    )
    v["retain_note"] = (
        f"{len(placed)} 件已登记释放，{len(accepted)} 件通过物理留置验收，其中 {tt['flush']} 件还通过肩面加严条件。按测得占用及此后的刚体轨迹，{sum(x['occupancy_xy_bound_mm'] <= x['safety_pad_mm'] for x in placed)} 件的水平偏差上界未超过各自的水平膨胀量。"
    )
    v["clearance_note"] = (
        f"第一件留置后又发起 {dc['issued_after_first']:,} 次操作，其中 {sum(q['locked'] > 0 and q['outcome'] != 'not_closed' for q in a):,} 次有完整结果。"
        f"这段期间最早放下的件需要一直留在原工位，最长观测时段为 {max(x['settle_s'] for x in placed) / 60:.1f} min。"
    )
    v["pairs_note"] = (
        f"有 {sum(q['pairs'] > 0 for q in b)} 板记录到规定的刚体干涉对，共 {tt['pair_reports']} 条报告。"
        if tt["pair_reports"]
        else "全部 20 板均未记录到这两类刚体干涉。"
    )
    v["failure_lead"] = (
        f"控制器自行走到终点 {sm['finished']} 板，独立验收通过 {ok} 板，加严验收通过 {strict} 板。"
        + (
            "未通过原因包括" + "、".join(f"种子 {i} {e}" for i, e in why) + "。"
            if why
            else "全部指定回合均通过整板验收。"
        )
    )
    v["safety_table"] = distribution(
        [
            (label, [q[key] for q in b])
            for label, key in [
                ("每板触觉合力峰值 N", "peak_est_N"),
                ("关节指令最大速度比", "cmd_speed_ratio"),
                ("关节最小限位余量 °", "joint_limit_deg"),
                ("机械臂包络最小余量 mm", "arm_guard_mm"),
                ("板面高度有符号误差 mm", "plane_error_mm"),
            ]
        ]
    )
    v["risk_note"] = (
        f"{sum(q['alert_count'] > 0 for q in b)} 板出现探测告警。闭合工位探测中共 {guard['alerts']} 次触发告警，其中写入地图 {guard['alerted_admissions']} 次。{unfinished} 次发起的操作缺少完整结果，不能以之前成功的探测替代。"
    )
    v["threshold_note"] = f"整板通过 {ok}/20。" + (
        "本次达到固定二十组至少十九组完成的要求。" if ok >= 19 else f"距离 19 板目标还差 {19 - ok} 板。"
    )
    v["risk_list"] = table(
        ["核查内容", "回合数或记录数", "判读"],
        [
            ["控制结束前停止", f"{20 - sm['finished']}/20", "含保护或计算异常"],
            ["完成后被独立审核拒收", f"{sm['finished'] - ok}/{sm['finished']}", "完成指令仍须满足留置条件"],
            ["通过但不满足加严条件", f"{ok - strict}/{ok}", "加严判据单独列示"],
            ["物理反馈不一致", f"{tt['mismatches']}/{tt['frames']:,}", "重放只读原指令"],
        ],
    )
    v["refresh_note"] = (
        f"在 {len(scans):,} 次闭合的工位探测中，{guard['scans']:,} 次进入横扫，{guard['braked']:,} 次记录到制动标记。{guard['renewed_probes']} 次触发了 {guard['renewals']} 次局部参考重采，其中 {guard['renewed_admissions']} 次探测最后产生新孔缘点。"
    )
    v["guard_table"] = distribution(
        [
            (label, [q[k] for q in scans if q["scan"]])
            for label, k in [
                ("横扫最大单步 mm", "max_step_mm"),
                ("编码器方向滞后峰值 mm", "max_pending_mm"),
                ("横扫和保持峰值 N", "scan_peak_N"),
                ("卸载水平累计路程 mm", "path_mm"),
                ("卸载最大单步 mm", "return_step_mm"),
                ("材料点分离位移 mm", "material_motion_mm"),
                ("连续低载拍数", "quiet_frames"),
                ("卸载时间 s", "duration_s"),
            ]
        ]
    )
    v["reference_note"] = (
        f"{guard['referred']:,} 段记录了重力复算分支。支撑首帧相对最近空载参考的最大间隔为 {guard['corrected_stats']['first_age_s']['maximum']:.3f} s，末帧为 {guard['corrected_stats']['last_age_s']['maximum']:.3f} s。两者分别要求小于 12 s 和不超过 17 s。"
    )
    flank = guard["flank"]
    v["flank_note"] = (
        f"多轴件共复核 {flank['checked']} 个点候选，{flank['vetoed']} 次因局部余量不足 {flank['threshold_mm']:.2f} mm 被否决，涉及 {len(flank['affected_boards'])} 板。"
        f"这些否决段有 {flank['vetoed_pivot_frames']} 帧偏转、{flank['vetoed_admissions']} 个入图点。"
        f"实际偏转的 {flank['pivoted']} 个多轴件窗口中，{flank['checked_admissions']} 个最终入图。"
    )
    v["proof_note"] = (
        f"{guard['proofs']:,} 次横扫后的撤离保存了连续低载与材料点运动证据。逐段由测量重算，{guard['admitted_with_proof']:,}/{guard['admissions']:,} 个入图点具有分离证据。出现抬升再接触后重新核验 {guard['reacquisitions']} 次。"
    )
    ex = example_trace()
    first_e = ex[0]
    e = next(x for x in scans if x["seed"] == first_e["seed"] and x["event"] == first_e["event"])
    v["unload_intro"] = (
        f"种子 {e['seed']} 第 {e['step']} 步，以{NAME[next(x['held'] for x in c if x['seed'] == e['seed'] and x['event'] == e['event'])]}件探测第 {e['station']} 格。图中两条位移曲线都以卸载前末拍为零点，投影到原扫向的反方向。"
    )
    v["unload_case"] = (
        f"该段最大跟随差 {e['lag_mm']:.3f} mm，卸载峰值 {e['peak_N']:.3f} N。从末次支撑到确认分离经过 {e['proof_s'] - e['unload_s']:.3f} s。此时已有 {e['quiet_frames']} 拍连续低载，材料点相对该低载段首拍位移 {e['material_motion_mm']:.3f} mm。"
        + (
            "监测器已锁存跟随停滞预警。随后即使顺利退出，本次观测仍未入图。"
            if e["alert"]
            else "这一段在抬升确认净空后形成了合格孔缘点。"
        )
    )
    v["guard_note"] = (
        f"全批共 {guard['alert_reasons'].get('return_stall', 0)} 次以退路跟随停滞为首个作废原因。高频反馈中，夹爪的退让量可能先被指垫弹性吸收。将关节运动直接解释成尖端脱离，会高估退出进度。"
    )
    films = load(DIR / "videos.json")["films"]
    require(len(films) == 5 and all(x["seed"] in sm["successful_seeds"] for x in films), "movie membership")
    locations = video_index(films)
    by_step = {(r["seed"], r["step"]): r for r in locations}
    long_fine = [q for q in fine if q["seed"] == films[-1]["seed"]]
    v["locator"] = f"`results/videos/actions.csv` 列出五段视频的 {len(locations):,} 次操作。"
    if long_fine and any(q["new_start"] for q in long_fine):
        first_fine = long_fine[0]
        good = next(q for q in long_fine if q["new_start"])
        begin = by_step[first_fine["seed"], first_fine["step"]]
        found = by_step[good["seed"], good["step"]]
        v["locator"] += (
            f"种子 {first_fine['seed']} 第 {begin['chapter']} 章，{begin['start_tc'][:5]} 开始第 "
            f"{first_fine['step']} 步补探，{found['start_tc'][:5]} 开始第 {good['step']} 步，"
            f"后者在第 {good['station']} 格取得有效自由段。"
        )

    def clock(s):
        return f"{int(s) // 60:02d}:{int(s) % 60:02d}"

    v["films_table"] = table(
        ["仿真时长排序", "种子", "原时长", "视频时长", "操作", "探测", "试装", "入图点"],
        [
            [
                label,
                x["seed"],
                clock(x["last_s"] - x["first_s"]),
                clock(x["media"]["seconds"]),
                x["actions"],
                x["probes"],
                x["trials"],
                x["retained"],
            ]
            for label, x in zip(["最短", "约 25%", "约 50%", "约 75%", "最长"], films)
        ],
    )
    v["sample_film"] = films[2]["seed"]
    v["chapters"] = table(
        ["取件章"] + [f"种子 {x['seed']}" for x in films],
        [
            [name] + [clock(x["chapter_frames"][j] / x["media"]["fps"]) for x in films]
            for j, name in enumerate(NAMES)
        ],
    )
    v["coverage"] = (
        f"五段视频合计 {sum(x['media']['decoded'] for x in films):,} 个显示帧，覆盖 {sum(x['source_frames'] for x in films):,} 个源采样时刻及 {sum(x['stages'] for x in films):,} 个连续阶段。逐段核对后，缺失阶段 {sum(x['missing_stages'] for x in films)} 个，未覆盖源区间 {sum(x['missing_source_intervals'] for x in films)} 个。"
    )
    v["closing"] = (
        f"{v['threshold_note']}九件十二轴按同一块板上的联合任务验收，合计 {len(accepted)}/180 件留置合格，覆盖 {tt['axes']}/240 轴。"
    )
    v["closing_map"] = (
        f"首次放下星形件时，{sm['partial_map']}/{first} 板仍有工位没有通过匹配。随后新获得 {tt['after_added']:,} 个孔缘点。非星形件既使用旧证据，也继续产生新证据。"
    )
    v["closing_contact"] = (
        f"所有入图点至孔缘的平面距离中位数为 {sm['measured']['rim_mm']['median']:.3f} mm。在 {len(ref):,} 个有紧凑参考的点上，三维误差中位数为 {sm['measured']['compact_3d_mm']['median']:.3f} mm。"
    )
    tail = [q for q in ref if q["compact_3d_mm"] > 1.0]
    circular = next(q for q in u if q["stem"] == "trible")
    v["closing_tail"] = (
        f"三维误差超过 1 mm 的有 {len(tail)} 个，其中 {sum(q['held'] == circular['kind'] for q in tail)} 个来自三圆件。"
        f"该件承担 {circular['probes']:,} 次探测（{pct(circular['probes'], len(c))}），"
        f"触发 {circular['alerts']} 次告警。"
        "三维单点误差与整件定位误差的定义不同。单点可能沿孔缘偏移，工位拟合还会汇合多个方向的支撑和自由段证据。"
    )
    v["closing_cost"] = (
        f"每板仿真用时中位数为 {np.median(elapsed):.1f} min。"
        f"{len(cov['boards'])} 板耗尽常规候选，实际追加 {cov['probes']} 次网格补探。"
    )
    v["closing_seat"] = (
        f"合计 {len(ent)} 次入口声明和 {tt['seating_passes']} 次落座信号，离线分别判出 {tt['false_entries']} 和 {tt['false_seats']} 次明显误报。整板仍须满足释放后保持和干涉判据。"
    )
    return v


def main():
    src = (HERE / "results.template.md").read_text(encoding="utf-8")
    v = make()
    (HERE / "results.md").write_text(src.format(**v), encoding="utf-8")


if __name__ == "__main__":
    main()
