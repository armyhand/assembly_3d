"""Render the existing stop report. Keep history separate from the official roster."""

from report.charts import DIR
from report.layout import HERE, table
from tools.v6_evidence import rows
from tools.v6_results import SEEDS, load, require


def make():
    summary = load(DIR / "summary.json")
    guard = load(DIR / "guards.json")
    lineage = load(DIR / "recovery.json")
    boards = {r["seed"]: r for r in rows(DIR / "boards.csv")}
    old = rows(DIR / "historical_stops.csv")
    dev = rows(DIR / "recovery.csv")
    pivot = rows(DIR / "pivot_stops.csv")
    partial = rows(DIR / "partial_development.csv")
    sparse = rows(DIR / "coverage_development.csv")
    audits = rows(DIR / "probe_guards.csv")
    stopped = rows(DIR / "failure_paths.csv")
    old_seeds = sorted(r["seed"] for r in old)
    require(
        old_seeds == lineage["archived_stops"] == sorted(r["seed"] for r in dev) and len(old_seeds) == 9,
        "historical stops",
    )
    require(not any(r["counted"] for r in old + dev + pivot + partial + sparse), "historical contribution")
    require(
        list(boards) == list(SEEDS)
        and [q["seed"] for q in stopped] == [i for i, b in boards.items() if not b["complete"]],
        "incomplete official records",
    )
    ok = summary["complete"]["k"]
    n = sum(boards[i]["complete"] for i in old_seeds)
    require(20 - ok == len(stopped), "acceptance mismatch")
    v = dict(ok=ok, remaining=len(stopped))
    v["main"] = f"本次整板通过 {ok}/20，曾停机的九板中有 {n} 板通过。"
    v["expiry_table"] = table(
        ["开发种子", "操作", "参考 s", "首拍 s", "末拍 s", "首拍龄 s", "末拍龄 s"],
        [
            [q["seed"], q["step"]]
            + [
                f"{q[k]:.3f}"
                for k in ["reference_s", "first_support_s", "last_support_s", "first_age_s", "last_age_s"]
            ]
            for q in dev
        ],
    )
    v["age_message"] = (
        f"实际有 {sum(q['start_expired'] for q in dev)} 段在首拍已过期，{sum(q['end_expired'] for q in dev)} 段末拍超时。"
    )
    d = guard["corrected_stats"]
    v["renewal_message"] = (
        f"本次 {guard['renewed_probes']} 次工位探测共续采 {guard['renewals']} 次，其中 {guard['renewed_admissions']} 次探测最终写入新点。记录重力复算分支的窗口中，参考龄最大值在首拍和末拍分别为 {d['first_age_s']['maximum']:.3f} s 与 {d['last_age_s']['maximum']:.3f} s。"
    )
    require(
        [x["seed"] for x in pivot] == [11, 24] and all(x["below_new_minimum"] for x in pivot), "pivot cases"
    )
    p, q = pivot
    require(
        p["unload_ticks"] == 3 and q["unload_ticks"] == 0 and p["n4_ticks"] == q["n4_ticks"] == 9,
        "stop sequence",
    )
    v["pivot_outcome"] = (
        f"加入参考重采后，同一份名单中有 {lineage['pre_flank_completed']}/20 板通过。下列两板都已放下三件，随后用三圆件探测。在 N4 第九拍，在手件姿态发生突变。两次保护的报错文字相同，但对应不同时间。"
    )
    v["pivot_table"] = table(
        ["开发种子", "操作", "工位", "最低点浅入", "支点余量", "估计角变化", "重放角变化"],
        [
            [
                x["seed"],
                x["step"],
                x["station"],
                f"{x['lowest_depth_mm']:.3f} mm",
                f"{x['reserve_mm']:.3f} mm",
                f"{x['last_n4_est_angle_jump_deg']:.3f}°",
                f"{x['last_n4_audit_angle_jump_deg']:.3f}°",
            ]
            for x in pivot
        ],
    )
    axial = "、".join(f"{z:+.3f}" for z in p["unload_fz_N"])
    v["unload_11"] = (
        f"偏转末拍估计合力为 {p['last_n4_norm_N']:.3f} N。随后三帧卸载反馈的轴向估计依次为 {axial} N。末拍低于 −0.75 N，触发停止。考虑一拍指令延迟，已对应反馈的水平和竖直目标位移仅有 {p['observed_xy_mm']:.3f}、{p['observed_z_mm']:.3f} mm。"
    )
    v["unload_24"] = (
        f"偏转末两拍的估计合力由 {q['penultimate_n4_norm_N']:.3f} N 变为 {q['last_n4_norm_N']:.3f} N，超过 2.60 N。状态已切至卸载，但首次检查的仍是 N4 反馈，发出的卸载目标为零。不能据报错推断已经上抬并卡住。"
    )
    fld = guard["flank"]
    v["flank_outcome"] = (
        f"本次逐段复算了 {fld['checked']} 次轴向余量，其中 {fld['vetoed']} 次被拒绝，涉及 {len(fld['affected_boards'])} 板。拒绝段的偏转拍数为 {fld['vetoed_pivot_frames']}，入图点数为 {fld['vetoed_admissions']}。实际进入偏转的多轴件窗口中，最小余量为 {fld['pivoted_stats']['flank_min_mm']['minimum']:.4f} mm。"
    )
    by_seed = {r["seed"]: r for r in partial}
    early = [r for r in partial if not r["complete"]]
    require([r["seed"] for r in early] == lineage["partial_stops"], "missing partial stop")
    v["incomplete_note"] = (
        f"加入轴端检查的中间版本出现两次停机后，已无法达到 19/20。只收完已启动的 {len(partial)} 板，未启动种子 "
        + "、".join(map(str, lineage["partial_not_started"]))
        + "。下表仅列该阶段未通过的记录，不计算这份不完整名单的成功率。"
    )
    v["partial_table"] = table(
        ["开发种子", "末步", "已释放", "反馈阶段", "合力估计", "余量否决", "保护分支"],
        [
            [
                r["seed"],
                r["step"],
                r["releases"],
                r["last_phase"],
                f"{r['last_norm_N']:.3f} N" if r["last_norm_N"] is not None else "无有效值",
                f"{r['flank_vetoes']}/{r['flank_checks']}",
                (
                    "卸载前越限"
                    if r["unload_ticks"] == 0
                    else "卸载期越限"
                    if r["motion"] == "UNLOAD"
                    else "无可执行动作"
                    if r["phase"] == "design"
                    else "横扫越限"
                    if r["motion"] == "N3"
                    else "保护停止"
                ),
            ]
            for r in early
        ],
    )
    x, y = by_seed[11], by_seed[18]
    require(x["prior_phase"] == "N4" and y["prior_phase"] == "N3", "terminal timing")
    v["partial_note"] = (
        f"种子 11 的局部余量为 {x['local_reserve_mm']:.3f} mm，偏转第 {x['n4_ticks']} 拍仍出现突增，卸载目标数为零。"
        f"种子 18 在横扫后进入卸载，没有偏转，{y['unload_ticks']} 拍保持目标相对横扫末目标最大位移为 {y['max_unload_target_step_mm']:.3f} mm。"
        f"种子 14 在横扫时触发 4.5 N 硬保护。种子 17 已完成 {by_seed[17]['step']} 步，下一步找不到安全候选。"
    )
    cl = guard["round_cluster"]
    v["round_note"] = (
        f"本次正式三圆件工位探测 {cl['probes']} 次，横扫 {cl['scans']} 次，偏转 {cl['pivots']} 次，入图 {cl['admitted']} 点。"
        f"实发横扫最大单步为 {cl['stats']['max_step_mm']['maximum']:.4f} mm。"
    )
    missed = [x for x in sparse if not x["complete"]]
    gaps = [x for x in missed if x.get("site_probes") and x["phase"] == "design"]
    require([x["seed"] for x in missed] == lineage["coverage_stops"], "coverage history")
    v["coverage_history"] = (
        f"多圆轴减小倾角后、网格细分前的中间版本收完已启动的 {len(sparse)} 板，未启动 "
        + "、".join(map(str, lineage["coverage_not_started"]))
        + f"。其中 {len(missed)} 板未完成。下表列出只剩一格无孔缘点且规划停止的 {len(gaps)} 板。"
    )
    v["coverage_table"] = table(
        ["开发种子", "末步", "零点工位", "全局", "在手件探测", "实料", "受阻", "告警", "起点"],
        [
            [
                x["seed"],
                x["step"],
                x["empty_cells"][0],
                x["global_count"],
                x["held_probes"],
                x["solids"],
                x["blocked"],
                x["site_alerts"],
                x["site_starts"],
            ]
            for x in gaps
        ],
    )
    cov = guard["coverage"]
    same = [
        r
        for r in gaps
        if r["old_closed_events"] == r["unchanged_prefix"] and r["next_fine_step"] == r["step"] + 1
    ]
    v["coverage_actual"] = (
        "正式批次触发补探的种子为 " + ("、".join(map(str, cov["boards"])) or "无") + "。"
        f"共 {cov['probes']} 次，其中 {cov['near']} 次取受阻邻域。{cov['first_starts']} 次取得该格首个自由起点。"
        f"补探直接入图 {cov['added']} 点。表中 {len(same)}/{len(gaps)} 板在本次从头运行时，"
        "旧版停止前已闭合的事件逐行逐字节相同，下一步才首次补探。"
    )
    v["prior_result"] = (
        f"原先停机的九个种子，本次合计留置合格 {sum(boards[i]['accepted'] for i in old_seeds)} 件。"
    )
    compare = []
    for seed in old_seeds:
        b = boards[seed]
        g = [q for q in audits if q["seed"] == seed]
        require(len(g) == b["probes"] and sum(x["alert"] for x in g) == b["alert_count"], "evidence totals")
        compare.append(
            [
                seed,
                b["operations"],
                len(g),
                sum(q["scan"] for q in g),
                sum(q["renewals"] for q in g),
                b["alert_count"],
                b["retained"],
                b["accepted"],
                "通过" if b["complete"] else "未通过",
            ]
        )
    v["comparison"] = table(
        ["种子", "操作", "探测", "横扫", "续采", "告警", "入图", "合格件", "整板"], compare
    )
    guard9 = [r for r in audits if r["seed"] in old_seeds]
    v["follow_note"] = (
        f"这九板共触发 {sum(r['alert'] for r in guard9)} 次探测告警，其中 {sum(r['alert'] and r['added'] for r in guard9)} 次产生入图点。探测中有 {sum(r['scan'] for r in guard9)} 次横扫，{sum(r['proof_s'] is not None for r in guard9)} 次留下材料点分离证据。"
    )
    v["outcome"] = (
        f"本批全部二十板中，{ok} 板通过主判据，{summary['strict']['k']} 板通过加严判据。控制器提前停止 {20 - summary['finished']} 板，走完闭环后未通过整板验收 {summary['finished'] - ok} 板。"
    )
    sc = guard["proof_stats"]
    v["guards_table"] = table(
        ["核查项", "分母或适用范围", "本次记录"],
        [
            ["告警后入图", "所有触发告警的探测", f"{guard['alerted_admissions']} / {guard['alerts']}"],
            [
                "入图前有分离证据",
                "所有新入图孔缘点",
                f"{guard['admitted_with_proof']} / {guard['admissions']}",
            ],
            ["最少连续低载拍", "有分离证据的横扫", f"{sc['quiet_frames']['minimum']:.0f} 拍"],
            ["最小材料点运动量", "低载段首拍至确认时", f"{sc['material_motion_mm']['minimum']:.4f} mm"],
            ["最大水平累计路程", "同次横扫后的减载", f"{sc['path_mm']['maximum']:.4f} mm"],
            ["最大水平步长", "同次横扫后的减载", f"{sc['return_step_mm']['maximum']:.4f} mm"],
            ["抬升后重新确认分离", "全部已闭合工位探测", f"{guard['reacquisitions']} 次"],
        ],
    )
    if stopped:
        v["terminal_message"] = "\n\n".join(
            f"种子 {x['seed']} 在第 {x['step']} 步、{x['stamp_s']:.3f} s 结束，最后阶段为 `{x['motion']}`。完成 {x['released']} 次释放，{x['accepted']} 件留置合格。终态记录为 `{x['error'] or '、'.join(x['reasons'])}`。"
            for x in stopped
        )
    else:
        v["terminal_message"] = (
            "本次没有整板未通过的记录。遇到告警后安全退回仍需重新规划，原异常段不得补记。上次九个种子的分析说明了修改依据。本批没有设置对照组或消融组，无法据此单独估算减速、支点门槛或卸载策略各自的贡献。"
        )
    return v


if __name__ == "__main__":
    source = (HERE / "failures.template.md").read_text(encoding="utf-8")
    (HERE / "failures.md").write_text(source.format(**make()), encoding="utf-8")
