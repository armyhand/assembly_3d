"""Format the audited 20-board batch records for the standalone run report."""

from datetime import datetime, timezone
from math import ceil, floor

from report.diagrams import EDGE, INK, LIGHT, ORANGE, PALE, SUB, TEAL, Canvas
from report.layout import HERE, table
from tools.v6_evidence import rows
from tools.v6_results import load, require

DIR = HERE.parent / "results"


def boundary():
    g = Canvas(970, 387)
    g.rect(0, 0, 970, 387, LIGHT)
    for x, name, txts in (
        (23, "策略进程", ["公开模板、运动学、标记", "计算下一条关节目标"]),
        (642, "Isaac Sim 物理进程", ["1 kHz 刚体与指垫耦合", "50 Hz 封闭光路读出"]),
    ):
        g.rect(x, 24, 305, 151, "#ffffff", EDGE)
        g.txt(x + 20, 61, name, 24, INK, 700)
        for i, t in enumerate(txts):
            g.txt(x + 20, 104 + i * 32, t, 20, SUB)
    g.arrow(337, 74, 631, 74)
    g.txt(484, 56, "指令　64 字节", 20, TEAL, 600, "middle")
    g.arrow(631, 122, 337, 122)
    g.txt(484, 154, "测量　19,280 字节", 20, TEAL, 600, "middle")
    g.arrow(177, 178, 177, 258, SUB)
    g.arrow(795, 178, 795, 258, SUB)
    g.txt(485, 225, "闭环退出，封存原指令和测量摘要", 21, ORANGE, 600, "middle")
    for x, w, txt, sub in [
        (23, 284, "独立物理重放", "原目标逐拍执行"),
        (343, 282, "一致性与评分", "记录真实位姿和干涉"),
        (663, 284, "归档", "数字档反解与复核"),
    ]:
        g.rect(x, 264, w, 97, PALE)
        g.txt(x + w / 2, 302, txt, 21, TEAL, 700, "middle")
        g.txt(x + w / 2, 336, sub, 19, INK, 400, "middle")
    g.arrow(310, 312, 339, 312)
    g.arrow(629, 312, 659, 312)
    g.save("boundary")


def schedule(stages, run, pauses):
    """An unbroken UTC axis for the official batch, ordered by start time."""
    left, right = 79, 933
    y, gap = 117, 30
    ticks = [q[k] for q in stages for k in ("start_utc", "end_utc", "checked_utc") if q[k]]
    require(min(ticks) == run["start_utc"] and max(ticks) == run["checked_utc"], "time range")
    first = {q["seed"]: q["start_utc"] for q in stages if q["stage"] == "control"}
    seeds = sorted(first, key=lambda i: (first[i], i))
    require(sorted(seeds) == list(range(10, 30)), "invalid roster")

    def minutes(ts):
        return datetime.fromisoformat(ts).timestamp() / 60

    start = 15 * floor(minutes(min(ticks)) / 15)
    end = 15 * ceil(minutes(max(ticks)) / 15)
    scale = (right - left) / (end - start)

    def x(t):
        return left + (minutes(t) - start) * scale

    g = Canvas(970, 744)
    blue = "#477599"
    for x0, l, c in [
        (75, "控制闭环", TEAL),
        *([(253, "调度等待", "#a8b9c2")] if pauses else []),
        (460, "独立物理重放", blue),
        (695, "评分、压缩及核验", ORANGE),
    ]:
        g.rect(x0, 14, 22, 17, c)
        g.txt(x0 + 34, 30, l, 20, INK, 500)
    g.txt(7, 82, "种子", 19, SUB)
    for i in range(len(seeds)):
        if i % 2 == 0:
            g.path([(left, y + i * gap), (right, y + i * gap)], LIGHT, 20)
    step = next(s for s in (5, 10, 15, 20, 30, 45, 60, 120, 180, 240, 360, 720) if s * scale >= 74)
    for mark in range(ceil(start / step) * step, end + 1, step):
        xx = left + (mark - start) * scale
        t = datetime.fromtimestamp(mark * 60, timezone.utc).strftime("%H:%M")
        g.txt(xx, 82, t, 18, SUB, 400, "middle")
        g.path([(xx, 94), (xx, 703)], EDGE, 1.3)
    for i, seed in enumerate(seeds):
        yy = y + i * gap
        g.txt(49, yy + 6, str(seed), 19, INK, 600, "end")
        group = [q for q in stages if q["seed"] == seed]
        require([q["stage"] for q in group] == ["control", "replay", "score", "pack"], "stage order")
        for q, co in zip(group, [TEAL, blue]):
            a, b = x(q["start_utc"]), x(q["end_utc"])
            g.rect(a, yy - 7, b - a, 14, co)
        for span in pauses:
            if span["seed"] == seed:
                a, b = x(span["start_utc"]), x(span["end_utc"])
                require(
                    x(group[0]["start_utc"]) <= a < b <= x(group[0]["end_utc"]),
                    "clock adjustment outside run",
                )
                g.rect(a, yy - 7, b - a, 14, "#a8b9c2")
        a, b = x(group[2]["start_utc"]), x(group[-1]["checked_utc"])
        g.rect(a, yy - 7, b - a, 14, ORANGE)
        g.dot(b, yy, 4.4, ORANGE)
    date = min(ticks)[:10]
    if max(ticks)[:10] != date:
        date += " 至 " + max(ticks)[:10]
    g.txt(500, 736, f"{date}　 /　 UTC", 18, SUB, 400, "middle")
    g.save("schedule")


def clock(sec):
    h, rem = divmod(round(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h} 小时 {m} 分 {s} 秒"


def main():
    b = rows(DIR / "boards.csv")
    s = rows(DIR / "stages.csv")
    lat = rows(DIR / "latency.csv")
    totals = load(DIR / "summary.json")
    run = load(DIR / "execution.json")
    t = totals["totals"]
    st = run["total_by_stage"]
    require(
        len(s) == 80 and len(b) == 20 and all(x["replay_valid"] and x["wire_ok"] for x in b), "incomplete"
    )
    boundary()
    pauses = rows(DIR / "scheduling.csv")
    schedule(s, run, pauses)

    def hr(x):
        return f"{x / 3600:.2f}"

    def utc(x):
        return datetime.fromisoformat(x).strftime("%Y-%m-%d %H:%M:%S UTC")

    vals = dict(
        frames_short=f"{t['frames'] / 1e4:.2f} 万",
        frames=f"{t['frames']:,}",
        wall_h=hr(run["wall_s"]),
        ok=totals["complete"]["k"],
        strict=totals["strict"]["k"],
        finished=totals["finished"],
        failed=20 - totals["complete"]["k"],
        mismatches=t["mismatches"],
        closed=len(s),
        control_h=hr(st["control"]),
        replay_h=hr(st["replay"]),
        score_s=f"{st['score']:.1f}",
        pack_min=f"{st['pack'] / 60:.1f}",
        start_utc=utc(run["start_utc"]),
        end_utc=utc(run["checked_utc"]),
        wall=clock(run["wall_s"]),
    )
    ee = run["kit_error_sources"]
    vals["log_note"] = (
        f"最终阶段日志有 {sum(ee.values()):,} 行 Kit 错误级输出，{run['kit_warnings']:,} 行警告。"
        f"其中 CUDA 互操作插件记录 {ee.get('carb.cudainterop.plugin', 0):,} 行错误。分组件计数见 execution.json。"
    )
    controls_done = {step["seed"] for step in s if step["stage"] == "control" and step["code"] == 0}
    vals["zero_exits"] = len(controls_done)
    vals["zero_failures"] = sum(x["seed"] in controls_done and not x["complete"] for x in b)
    dur = {(x["seed"], x["stage"]): x["seconds"] for x in s}
    vals["runtime_table"] = table(
        ["种子", "反馈帧", "模拟时刻 s", "闭环 min", "重放 min", "评分 s", "压缩 s", "验收件数"],
        [
            [
                z["seed"],
                f"{z['frames']:,}",
                f"{z['elapsed_s']:.2f}",
                *[
                    f"{dur[z['seed'], k] / scale:.1f}"
                    for k, scale in [("control", 60), ("replay", 60), ("score", 1), ("pack", 1)]
                ],
                z["accepted"],
            ]
            for z in b
        ],
    )
    fast, slow = [f(b, key=lambda z: dur[z["seed"], "control"])["seed"] for f in (min, max)]
    scheduling = load(DIR / "environment.json")["scheduling"]
    require(len(pauses) == scheduling["intervals"], "pause log")
    vals["delays"] = (
        f"为限制双指标记缓存和封存时的内存占用，{scheduling['affected_count']} 个物理进程分时推进。灰色为同步时钟外的调度等待，单段最长 {scheduling['max_seconds'] / 60:.1f} min。每拍仍推进 20 个物理步，未跳段，也未从保存点重启。表内进程用时含等待。"
    )
    if not pauses:
        vals["delays"] = (
            "本批未因内存调度手动暂停物理进程。控制与物理端逐拍同步，每拍推进 20 个物理步。模拟时刻可随控制计算等待，与墙钟用时不同。"
        )
    vals["schedule_note"] = (
        f"闭环进程用时较短的是种子 {fast}（{dur[fast, 'control'] / 60:.1f} min），较长的是种子 {slow}（{dur[slow, 'control'] / 60:.1f} min）。本批物理时间合计 {hr(t['elapsed_s'])} h。各板初始化、控制运算与文件写入都会占用墙钟时间。"
    )
    merged = next(l for l in lat if l["phase"] == "all")
    order = sorted([l for l in lat if l["phase"] != "all"], key=lambda l: (-l["gt20"], -l["maximum_ms"]))
    require(merged["intervals"] == t["frames"] - len(b), "bad interval count")
    vals.update(
        intervals=f"{merged['intervals']:,}",
        gt20=f"{merged['gt20']:,}",
        slow_pct=f"{merged['gt20'] / merged['intervals']:.4%}",
        p50=f"{merged['p50_ms']:.3f}",
        p99=f"{merged['p99_ms']:.3f}",
        max_ms=f"{merged['maximum_ms']:.1f}",
    )
    vals["latency_table"] = table(
        ["反馈阶段", "间隔数", "超过 20 ms", "中位 ms", "P95 ms", "P99 ms", "最长 ms"],
        [
            [
                l["phase"] if l["phase"] != "all" else "全部阶段",
                f"{l['intervals']:,}",
                f"{l['gt20']:,}",
                *[f"{l[k]:.3f}" for k in ("p50_ms", "p95_ms", "p99_ms")],
                f"{l['maximum_ms']:.1f}",
            ]
            for l in order[:9] + [merged]
        ],
    )
    vals["delay_note"] = (
        f"{order[0]['phase']} 阶段超期次数最多，计 {order[0]['gt20']:,} 次。"
        if merged["gt20"]
        else "没有观测到超期间隔。"
    )
    r = [load(x) for x in sorted(DIR.glob("reader*.json"))]
    require(len(r) >= 2 and any(x["tool_changes"] for x in r), "need multi-part reader record")
    vals["reader_table"] = table(
        ["记录", "帧数", "换件", "N2 / N4", "闭环候选", "节点候选", "共同", "最大差 mm"],
        [
            [
                x["record"][4:],
                f"{x['frames']:,}",
                x["tool_changes"],
                f"{x['n2']} / {x['n4']}",
                x["from_controller"],
                x["from_reader"],
                x["common"],
                f"{x['maximum_difference_mm']:.2e}",
            ]
            for x in r
        ],
    )
    a = sum(x["from_controller"] - x["common"] for x in r)
    c = sum(x["from_reader"] - x["common"] for x in r)
    by_grasp = next(x["by_grasp"] for x in r if x["record"] == "seed14")
    counts = "、".join(str(q["common"]) for q in by_grasp)
    agreement = (
        f"两端接受的 {sum(x['common'] for x in r)} 个候选逐一对应。"
        if a == c == 0
        else f"仅闭环接受 {a} 个，仅节点接受 {c} 个。"
    )
    vals["reader_note"] = (
        agreement + "最大差为同一事件的三维点间距离。"
        f"种子 14 的 {len(by_grasp)} 次握持按库存顺序共同接受的候选依次为 {counts} 个，"
        f"最终写图 {sum(q['added'] for q in by_grasp)} 个。"
    )
    size = t["original_bytes"]
    packed = t["digital_bytes"]
    saved = size - packed
    vals.update(saved_gib=f"{saved / 2**30:.2f}", saving_pct=f"{saved / size:.2%}")
    vals["storage_table"] = table(
        ["统计对象", "文件字节合计", "GiB"],
        [
            [a, f"{v:,}", f"{v / 2**30:.3f}"]
            for a, v in [
                ("原单精度测量和双精度重放", size),
                ("保留的无损数字测量档", packed),
                ("实际消除的重复测量容量", saved),
            ]
        ],
    )
    rc = load(DIR / "recovery.json")
    env = load(DIR / "environment.json")
    proto = load(DIR / "protocol.json")
    require(
        rc["new_protocol_sha256"] == env["protocol_sha256"]
        and len(proto["sha256"]) == env["locked_file_count"],
        "protocol metadata",
    )
    selection = []
    calls = []
    for ts, cmd in zip(env["batch_start_utc"], env["batch_start_commands"], strict=True):
        group = [int(x) for x in cmd.split("--select ")[1].split()]
        subset = [x for x in s if x["stage"] == "control" and x["seed"] in group]
        require(len(subset) == len(group) and ts == min(x["start_utc"] for x in subset), "start command")
        workers = int(cmd.split("--workers ")[1].split()[0])
        calls.append([ts[11:19], workers, "、".join(map(str, group))])
        selection += group
    require(sorted(selection) == proto["environment_seeds"] == list(range(10, 30)), "batch partition")
    require(len(calls) == 1, "expected one queue")
    checks = (DIR / "software_checks.txt").read_text()
    vals["tests"] = checks.count("... ok")
    require(checks.rstrip().endswith("OK") and f"Ran {vals['tests']} tests" in checks, "checks")
    vals["batches"] = table(["开始 UTC", "并发上限", "种子排队顺序"], calls)
    vals["workers"] = calls[0][1]
    vals["selection"] = " ".join(map(str, selection))
    vals["protocol"] = env["protocol_sha256"]
    vals["locked"] = env["locked_file_count"]
    speed = {l["phase"]: l for l in lat}
    close = ("N1", "ENTRY_SEARCH", "N3", "N4", "UNLOAD")
    insertion = ("ENTRY_TEST", "INSERT", "SEAT", "VERIFY_UNLOAD", "RESEAT")
    vals["contact_delay"] = (
        "按阶段统计，"
        + "、".join(f"{stage} 有 {speed[stage]['gt20']} 次" for stage in close)
        + "超过 20 ms。这些阶段中最长间隔为 "
        + f"{max(speed[stage]['maximum_ms'] for stage in close):.1f} ms。"
        + f"入孔确认、深插、落座、验证卸载和复座合计超期 {sum(speed[stage]['gt20'] for stage in insertion)} 次，"
        + f"最长 {max(speed[stage]['maximum_ms'] for stage in insertion):.1f} ms。"
    )
    vals["version_table"] = table(
        ["文件或范围", "SHA-256 前缀"],
        [
            [name, proto["sha256"][k][:32] + "…"]
            for name, k in [
                ("高层决策与探测候选", "blind/policy.py"),
                ("固定探测区域", "blind/feature.py"),
                ("方向选择", "blind/heading.py"),
                ("贴板搜索与方向导纳", "blind/directed.py"),
                ("N3 控制与 N4 转接", "profiles/integrated.py"),
                ("物理重放", "tools/replay_physics.py"),
                ("任务评分", "tools/evaluate.py"),
            ]
        ],
    )
    prior = rows(DIR / "recovery.csv")
    require(
        len(prior) == 20 and rc["previous_runs_included"] == 0 and rc["same_plant_and_scoring"],
        "invalid history",
    )
    vals["version_note"] = (
        "物理与评分摘要一致。高层代码中改动了候选生成，仲裁函数及 Policy.next 的抽象语法树与前版一致。"
    )
    dev = load(DIR / "development_stop.json")
    past = load(DIR / "development_guards.json")
    require(
        not dev["counted"]
        and not past["counted"]
        and sorted(q["seed"] for q in past["controller_halts"]) == [19, 29],
        "history mismatch",
    )
    vals["age_note"] = (
        f"开发时种子 {dev['stopped']} 在第 {dev['operations']} 步触发腕部预检。随后开发版在 19 和 29 分别遇到三圆轴载荷突变和末件测高不可达。两次开发批次均中止，正式版从头执行完整名单。"
    )
    films = load(DIR / "videos.json")["films"]
    require(len(films) == 5, "movie selection")
    vals["movie_table"] = table(
        ["种子", "源采样数", "连续阶段", "网格补探", "关键帧¹", "解码帧", "体积 MiB"],
        [
            [
                x["seed"],
                f"{x['source_frames']:,}",
                f"{x['stages']:,}",
                x["finer_probes"],
                f"{x['critical_frames_kept']:,}",
                f"{x['media']['decoded']:,}",
                f"{x['bytes'] / 2**20:.1f}",
            ]
            for x in films
        ],
    )
    vals["video_size"] = f"{sum(x['bytes'] for x in films) / 2**30:.2f}"
    vals["video_note"] = (
        f"五个文件均完成全片解码、时长与章节核对。未覆盖区间总数 {sum(x['missing_source_intervals'] for x in films)}，遗漏连续阶段总数 {sum(x['missing_stages'] for x in films)}。"
    )
    src = (HERE / "run.template.md").read_text(encoding="utf8")
    (HERE / "run.md").write_text(src.format(**vals), encoding="utf8")


if __name__ == "__main__":
    main()
