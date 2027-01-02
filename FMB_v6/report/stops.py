"""Regenerate the existing failure appendix solely from the current sealed roster."""

from collections import Counter

from report.charts import DIR
from report.direction_diagrams import CN
from report.failure_figures import LABELS, bending, flank, loaded_entry, recovery_path, stage, waterfall
from report.findings import fmt, numbers, pct, short_why
from report.layout import HERE, table
from tools.v6_evidence import rows
from tools.v6_results import SEEDS, load, require

REASON = {
    "entry_boundary": "走完贴板距离",
    "entry_guard": "认证时效或停滞",
    "entry_overload": "认证载荷越限",
    "entry_grip_or_clearance": "握持或净空保护",
    "short_flank": "局部轴端支撑短",
    "no_wall": "未形成孔壁触发",
    "no_free_prefix_or_transient": "空程不足或瞬态",
    "pivot_unload": "偏转失载",
    "pivot_pivot_load": "偏转载荷越限",
    "not_on_held_cad": "偏离在手件表面",
    "preload_travel": "预载位移受限",
    "preload_collapse": "三圆轴预载骤降",
    "reverse_load": "卸载遇反向载荷",
    "return_stall": "退让无进展",
    "compressive_contact": "轴向压紧",
    "axial_contact": "高度方向受力",
    "renew_stop": "重采后再入停止",
    "reference_deadline": "参考即将过期",
    "tactile_warning": "标记或握持异常",
    "oblique_or_compressed": "斜向或压紧",
    "load_ceiling": "触觉载荷上限",
    "rapid_loading": "快速增载",
    "changed_axis": "支撑轴改变",
    "pivot_support_innovation": "支点残差突增",
    "load_reversal": "反力方向突变",
    "accepted": "合格但未写图",
    "pivot_moving_support": "支点移动",
    "pivot_direction_jump": "偏转方向突变",
    "growing_hold": "保持仍在增载",
    "unstable_preload": "预载波动",
    "ambiguous_support": "支点有歧义",
    "vertical": "法向接近竖直",
    "line_preload": "预载为线接触",
    "failed_return": "未通过回程检验",
    "outside_cap": "区外净空保护",
}


def recovery_example(guards, locations):
    """Check the entire adjacent sequence, including the two rejected opportunities."""
    wanted = [(20, step) for step in range(57, 61)]
    case = [r for r in guards if (r["seed"], r["step"]) in wanted]
    require(
        [(r["seed"], r["step"]) for r in case] == wanted
        and all(r["station"] == 3 and r["tool"] == "trible" and r["scan"] for r in case)
        and all(r["preload_collapse"] and not r["added"] and not r["n4_frames"] for r in case[:2])
        and all(r["added"] and r["n4_frames"] and not r["alert"] for r in case[2:]),
        "wrong four-step case",
    )
    recovery_path(case)
    clips = {r["step"]: r for r in locations if (r["seed"], r["step"]) in wanted}
    require(not clips or len(clips) == 4, "incomplete movie index for case")
    data = []
    for r in case:
        tc = clips.get(r["step"])
        if tc:
            require(
                tc["event"] == r["event"]
                and tc["heading_deg"] == r["heading_deg"]
                and tc["unload_tc"]
                and (bool(tc["collapse_history_tc"]) == r["preload_collapse"])
                and (bool(tc["pivot_tc"] and tc["mapped_tc"]) == r["added"]),
                "mismatched frame range for case",
            )
        data.append(
            [
                r["step"],
                f"{r['heading_deg']:g}°",
                fmt(r["flank_min_mm"]),
                r["n4_frames"],
                fmt(r["min_final_gap_mm"]),
                tc["collapse_history_tc"] or tc["wall_hold_tc"] if tc else fmt(r["unload_s"]),
                tc["mapped_tc"] or tc["unload_tc"] if tc else fmt(r["end_s"]),
            ]
        )
    if clips:
        last = ["复核起点", "卸载或入图"]
        how = (
            f"打开种子 20 第 {clips[57]['chapter']} 章。最后两列是片内分、秒和毫秒。"
            "前两行定位到骤降四拍的第一拍和卸载起点，后两行定位到五拍保持的第一拍和写图时刻。"
            "加速画面可暂停逐帧复核。"
        )
    else:
        last = ["卸载前 / s", "结束 / s"]
        how = "本板在后续第 104 步停机，未入选完整装配视频。最后两列为卸载前最后一拍和动作结束的仿真时刻。"
        alt = next((r for r in locations if r["seed"] == 28 and r["step"] == 80), None)
        if alt:
            later = next(r for r in locations if r["seed"] == 28 and r["step"] == 82)
            require(
                alt["collapse_history_tc"] and later["mapped_tc"] and later["station"] == alt["station"],
                "movie example must show the same station",
            )
            how += (
                f"片中同类保护见种子 {alt['seed']} 第 {alt['step']} 步，从 {alt['collapse_history_tc']} "
                f"看四拍变化，{alt['unload_tc']} 卸载。第 82 步 {later['mapped_tc']} 在同工位写图。"
            )
    return dict(
        case_data=table(["步", "方向", "轴端余量", "N4 拍数", "末段净空", *last], data),
        case_trigger="、".join(f"{r['collapse_load_N']:.4f}" for r in case[:2]),
        case_how=how,
    )


def open_example(guard, trace):
    """Link the hard stop to the pending action, distinct from completed alerts."""
    x = next(y for y in guard["interrupted_entries"] if y["seed"] == 20)
    tail = [a for a in trace if a["seed"] == x["seed"]]
    require(
        x["step"] == 104
        and x["tool"] == "trible"
        and x["station"] == 6
        and x["last_goal_change_rad"] < 1e-12
        and tail[-1]["source_phase"] == "ENTRY_SEARCH"
        and tail[-1]["phase"] == "UNLOAD"
        and tail[-1]["norm_N"] > 2.6
        and tail[-1]["fz_N"] > 0
        and tail[-1]["slip"] < 0.64
        and tail[-2]["norm_N"] > 0.75
        and min(x["n1_three_moments_Nmm"]) > 1.8,
        "terminal evidence changed",
    )
    milestone = x["first_three_loaded_ms"]
    loaded_entry(tail, milestone)
    return dict(
        stop_heading=x["heading_deg"],
        stop_n1=fmt(x["n1_depth_mm"]),
        stop_moment=fmt(min(x["n1_three_moments_Nmm"])),
        stop_duration=x["entry_ticks"],
        stop_along=fmt(x["entry_along_mm"]),
        stop_early=abs(milestone),
        stop_gap=fmt(x["min_physical_gap_mm"]),
        stop_outside=x["outside_contacts"],
        stop_jump=fmt(tail[-2]["audit_angle_step_deg"]),
        stop_displacement=fmt(tail[-2]["audit_handle_step_mm"]),
        stop_goals=fmt(tail[-1]["source_dz_mm"], 4),
        stop_data=table(
            ["时间 / ms", "反馈阶段", "前进", "估计深度", "物理深度", "合力", "竖向力", "力矩模"],
            [
                [
                    r["rel_ms"],
                    r["phase"],
                    fmt(r["along_mm"]),
                    fmt(-r["tip_z_mm"]),
                    fmt(r["audit_max_depth_mm"]),
                    fmt(r["norm_N"]),
                    fmt(r["fz_N"]),
                    fmt(r["moment_Nmm"], 2),
                ]
                for r in tail
                if r["rel_ms"] in (milestone, -40, -20, 0)
            ],
        ),
    )


def main():
    b = rows(DIR / "boards.csv")
    fail = rows(DIR / "failures.csv")
    direct = rows(DIR / "directed.csv")
    guards = rows(DIR / "probe_guards.csv")
    logs = load(DIR / "guards.json")
    f = logs["flank"]
    rec = load(DIR / "recovery.json")
    paired = rows(DIR / "recovery.csv")
    dev = load(DIR / "development_stop.json")
    require(
        [x["seed"] for x in b] == list(SEEDS)
        and [x["seed"] for x in fail] == [x["seed"] for x in b if not x["complete"]],
        "missing outcomes",
    )

    def key(x):
        return (x["seed"], x["step"])

    ops = {key(x): x for x in direct}
    require(list(ops) == list(map(key, guards)) and len(ops) == len(direct), "mismatched probe events")
    for r in guards:
        p = ops[key(r)]
        require(
            r["added"] == p["added"]
            and r["scan"] == p["scan"]
            and r["flank_veto"] == (p["outcome"] == "short_flank"),
            "disagreement between files",
        )
    rejected = [x for x in direct if not x["added"]]
    origin = Counter(stage(x) for x in direct)
    reasons = Counter(x["outcome"] for x in rejected)
    rejected_alert = sum(x["alert"] for x in rejected)
    g0 = [x for x in guards if x["flank_checked"]]
    g1 = [x for x in g0 if x["flank_veto"]]
    waterfall(direct)
    flank(g0)
    v = dict(
        ok=sum(x["complete"] for x in b),
        remaining=len(fail),
        strict=sum(x["strict"] for x in b),
        count=f"{len(direct):,}",
        lost=f"{len(rejected):,}",
        kept=f"{origin[4]:,}",
        alerts=rejected_alert,
        normal_lost=len(rejected) - rejected_alert,
        missing=logs["alerted_admissions"],
        proof=logs["admitted_with_proof"],
        veto=f["vetoed"],
        checked=f["checked"],
        pivot_veto=f["vetoed_pivot_frames"],
        added_veto=f["vetoed_admissions"],
        passed=f["checked_admissions"],
        n4=f["pivoted"],
        old_veto=rec["old_counts"]["flank_vetoes"],
    )
    if fail:
        v["main"] = (
            f"种子 {numbers(x['seed'] for x in fail)} 未通过整板验收。表中保留停止前已经完成的操作。"
        )
        v["ending"] = table(
            ["种子", "阶段", "已释放", "末步", "最后时刻 / s", "结局"],
            [
                [
                    r["seed"],
                    r["motion"],
                    r["released"],
                    r["last_decision_step"],
                    fmt(r["last_s"], 2),
                    short_why(next(h for h in b if h["seed"] == r["seed"])),
                ]
                for r in fail
            ],
        )
    else:
        v["main"] = (
            "本轮二十板全部通过整板验收，没有未完成种子。本附报告追踪仍会使一次探测失效的条件，以及控制器怎样恢复。"
        )
        v["ending"] = (
            "本轮 `failures.csv` 只有表头。所有种子最终完成九件留置。板级计分没有把告警后安全退出视为完整任务失败，也没有把一次孔口受阻直接计为装配完成。"
        )
    v["stages"] = table(
        ["最后到达的环节", "次数", "占探测", "含告警", "未告警"],
        [
            [
                label,
                origin[i],
                pct(origin[i], len(direct)),
                sum(x["alert"] for x in direct if stage(x) == i),
                sum(not x["alert"] for x in direct if stage(x) == i),
            ]
            for i, label in enumerate(LABELS)
        ],
    )
    v["reason_table"] = table(
        ["记录原因", "原始字段", "次数", "占未入图", "涉及板数"],
        [
            [
                REASON.get(k, "其他保护"),
                f"`{k}`",
                n,
                pct(n, len(rejected)),
                len({x["seed"] for x in rejected if x["outcome"] == k}),
            ]
            for k, n in reasons.most_common(10)
        ],
    )
    v["tail"] = len(rejected) - sum(n for _, n in reasons.most_common(10))
    first, n = reasons.most_common(1)[0]
    v["lead_reason"] = (
        f"未写图最常见的记录为{REASON.get(first, first)}，共 {n:,} 次，占 {pct(n, len(rejected))}。"
    )
    long = max(b, key=lambda r: r["probes"])
    mostly = [r for r in rejected if r["seed"] == long["seed"]]
    v["longest"] = (
        f"种子 {long['seed']} 的工位探测最多，{long['probes']} 次中写图 {long['retained']} 次。未写图的动作中，全局 {sum(x['scope'] == 'global' for x in mostly)} 次，局部 {sum(x['scope'] == 'local' for x in mostly)} 次，手持三圆轴的有 {sum(x['tool'] == 'trible' for x in mostly)} 次。"
    )
    v["long_outcome"] = (
        f"该板共试装 {long['trials']} 次、留置验收 {long['accepted']} 件，整板结局为{short_why(long)}。"
    )
    inc = rec["paired"]["increased"]
    v["more"] = (
        f"与前版相比，种子 {numbers(inc)} 的探测数增加。" if inc else "同号比较中没有探测次数增加的板。"
    )
    v["source"] = table(
        ["动作来源", "执行", "认证", "通过", "进 N3", "写图", "写图率"],
        [
            [
                label,
                len(group),
                sum(x["entry_search"] for x in group),
                sum(x["entry_qualified"] for x in group),
                sum(x["scan"] for x in group),
                sum(x["added"] for x in group),
                pct(sum(x["added"] for x in group), len(group)),
            ]
            for value, label in [
                ("global", "全局覆盖"),
                ("ray", "局部射线"),
                ("local", "局部后验"),
                ("axis", "补轴"),
                ("refine", "细化"),
            ]
            if (group := [x for x in direct if x["source"] == value])
        ],
    )

    def desc(x):
        return f"种子 {x['seed']} 第 {x['step']} 步，{CN[x['tool']]}件沿 {x['heading_deg']:g}° 探测第 {x['station']} 格"

    examples = []
    for reason in [
        "depth_confirmed",
        "entry_boundary",
        "entry_overload",
        "entry_guard",
        "entry_grip_or_clearance",
    ]:
        group = [
            x for x in direct if x["entry_reason"] == reason and (reason != "depth_confirmed" or x["added"])
        ]
        if not group:
            continue
        row = sorted(group, key=lambda x: x["entry_mm"])[len(group) // 2]
        examples.append(
            [
                {"depth_confirmed": "通过并写图", **REASON}[reason],
                row["seed"],
                row["step"],
                CN[row["tool"]],
                fmt(row["entry_mm"], 2),
                fmt(row["final_depth_mm"]),
                fmt(row["peak_entry_N"]),
            ]
        )
    v["boundary"] = table(["结果", "种子", "步", "在手件", "位移", "末深度", "峰值力"], examples)
    v["zero"] = sum(x["entry_search"] and not x["entry_frames"] for x in direct)
    v["flank_table"] = table(
        ["在手件", "复核", "不足", "不足占比", "进入 N4", "写图", "最小余量"],
        [
            [
                CN[k],
                len(sub),
                sum(x["flank_veto"] for x in sub),
                pct(sum(x["flank_veto"] for x in sub), len(sub)),
                sum(x["n4_frames"] > 0 for x in sub),
                sum(x["added"] for x in sub),
                fmt(min(x["flank_min_mm"] for x in sub)),
            ]
            for k in dict.fromkeys(y["tool"] for y in g0)
            if (sub := [x for x in g0 if x["tool"] == k])
        ],
    )
    v["example_flank"] = "本轮没有触发局部支撑不足。"
    if g1:
        y = min(g1, key=lambda r: abs(r["flank_min_mm"] - 0.48))
        x = ops[key(y)]
        v["example_flank"] = (
            f"{desc(x)}。三拍最小轴向余量为 {y['flank_min_mm']:.6f} mm，低于 0.48 mm。该动作的物理区外最低净空为 {x['physical_gap_mm']:.3f} mm。未进入 N4，卸载结束时刻为 {y['end_s']:.3f} s。"
        )
    vv = [x for x in direct if x["alert"]]
    v["status"] = (
        f"其中 {sum(x['entry_search'] for x in vv)} 次经历过贴板认证，{sum(x['scan'] for x in vv)} 次到过 N3，"
        f"{sum(x['entry_search'] and x['scan'] for x in vv)} 次经历了这两个阶段。"
    )
    v["release"] = table(
        ["指标", "最小", "中位", "P95", "最大"],
        [
            [name, *[fmt(logs[group][key].get(h), prec) for h in ["minimum", "median", "p95", "maximum"]]]
            for name, group, key, prec in [
                ("末段净空 / mm", "probe_stats", "min_final_gap_mm", 3),
                ("低载连续拍数", "proof_stats", "quiet_frames", 1),
                ("支撑材料点位移 / mm", "proof_stats", "material_motion_mm", 3),
                ("水平卸载行程 / mm", "proof_stats", "path_mm", 3),
                ("单拍最大退让 / mm", "proof_stats", "return_step_mm", 3),
                ("卸载耗时 / s", "proof_stats", "duration_s", 2),
            ]
        ],
    )
    a = dev["analytic_reconstruction"]
    v["arm"] = (
        f"高位转腕目标为 {a['candidate_azimuth_deg']:g}°，对应约 {a['angle_deg']:.1f}° 姿态变化。通过 {a['sampled_targets']} 个路径采样重建，在进度 {a['worst_fraction']:.1%} 附近，第 {a['worst_joint']} 轴目标达到 {a['worst_degrees']:.3f}°，越过 ±{a['limit_deg']:g}° 的约束。此数值来自路径计算，关节没有实际越限。"
    )
    board22 = next(r for r in b if r["seed"] == dev["stopped"])
    v["new_arm"] = (
        f"本版种子 22 闭合 {board22['probes']} 次探测，留置验收 {board22['accepted']} 件，"
        f"整板{short_why(board22)}。两次策略的动作序列可提前分叉，不能按相同步号等同路径。"
    )
    issues = load(DIR / "development_guards.json")
    tail = rows(DIR / "development_trace.csv")
    case, height = issues["controller_halts"]
    require(
        not issues["counted"]
        and case["seed"] == 19
        and height["seed"] == 29
        and case["replay_verified_frames"]
        and height["replay_verified_frames"]
        and len(tail) == 41
        and tail[-1]["rel_ms"] == 0
        and all(r["source_phase"] == "N3" and abs(r["source_dz_mm"]) < 1e-6 for r in tail),
        "development trace",
    )
    bending(tail)
    v["observed"] = (
        f"种子 19 已放 {case['released']} 件。第 {case['steps']} 步手持三圆轴，"
        f"末拍竖向估计由 {tail[-2]['fz_N']:.3f} N 升至 {tail[-1]['fz_N']:.3f} N。"
        f"刚体重放显示最低点深度由 {tail[-2]['audit_max_depth_mm']:.3f} 降至 {tail[-1]['audit_max_depth_mm']:.3f} mm，"
        f"手柄单拍位移 {tail[-1]['audit_handle_step_mm']:.3f} mm。末段 Z 目标未变。"
        "信号与擦棱后支撑突变相符，离散接触记录不足以唯一确定成因。"
    )
    c = logs["round_cluster"]
    v["collapse"] = (
        f"将新规则应用到上述原读数，末拍前 {-case['first_preload_collapse_ms']} ms 已满足条件。"
        f"正式二十板中，`preload_collapse` 共触发 {c['collapse']} 次，相关动作执行 N4 共 "
        f"{c['collapse_n4_frames']} 拍、写图 {c['collapse_kept']} 次。不能用原读数预测改变动作后会发生什么。"
    )
    v["height_problem"] = (
        f"种子 29 已放 {height['released']} 件，椭圆件需独立触高。原四角四向共 {height['initial_candidates']} 条路径，"
        f"可用 {height['admissible']} 条。按当时在册障碍重新计算，扩展到外缘和 16 向后，"
        f"在 (158, 6) mm、67.5° 得到 {height['extended_margin_mm']:.3f} mm 的路径余量。这只表明有可尝试的路径。"
    )
    hc = logs["height"]
    latest = next(
        (r for r in rows(DIR / "height_checks.csv") if r["seed"] == 29 and r["tool"] == "oval"), None
    )
    v["height_use"] = (
        f"正式记录含 {hc['verified']} 次换件触高验证，扩展方位或位置使用 {hc['extended']} 次。"
        + (
            f"本轮 29 的椭圆件用{'扩展' if latest['extended'] else '常规'}位置实触，与板高相差 {latest['error_mm']:+.3f} mm。"
            if latest
            else "本轮 29 没有椭圆件测高通过记录。"
        )
    )
    v["current_dev"] = "、".join(f"种子 {r['seed']} {short_why(r)}" for r in b if r["seed"] in (19, 29))
    v.update(recovery_example(guards, rows(DIR / "videos" / "actions.csv")))
    v.update(open_example(logs, rows(DIR / "failure_trace.csv")))
    v["old"] = table(
        ["种子", "前版探测", "本轮探测", "写图", "总告警", "当前整板"],
        [
            [
                x["seed"],
                x["old_probes"],
                x["current_probes"],
                x["current_kept"],
                x["current_alerts"],
                short_why(next(y for y in b if y["seed"] == x["seed"])),
            ]
            for x in paired
            if x["seed"] in {11, 13, 14, 18, 19, 21, 24, 28, 29}
        ],
    )
    terminal = rows(DIR / "failure_paths.csv")
    v["fail_guide"] = (
        "本轮没有需追溯未闭合动作的整板停止。若现场触发硬保护，应保存最后两秒的原始标记、关节、夹指开度和目标记录，暂停自动复位。"
    )
    if fail:
        why = []
        for r in terminal:
            why.append(
                f"种子 {r['seed']} 第 {r['step']} 步。最后收到的反馈在 {r['stamp_s']:.3f} s，阶段 {r['last_feedback_phase']}，对应阶段 {r['last_source_phase']} 的指令。合力 {r['last_est_N']:.3f} N，竖向分量 {r['last_fz_N']:.3f} N。该板已留置验收 {r['accepted']} 件。"
            )
        v["fail_guide"] = "\n\n".join(why)
    text = (HERE / "failures.template.md").read_text(encoding="utf-8")
    (HERE / "failures.md").write_text(text.format_map(v), encoding="utf-8")


if __name__ == "__main__":
    main()
