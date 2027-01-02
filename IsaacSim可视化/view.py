"""Interactive Isaac Sim observer for the horizontal FMB_small assembly task."""

import argparse
import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
import signal
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT / "FMB_v6"
sys.path.insert(0, str(PROJECT))


def parse():
    cli = argparse.ArgumentParser(
        description="Isaac Sim 中查看水平 FMB_small 装配。默认只读回看既有轨迹。",
        allow_abbrev=False,
    )
    cli.add_argument("--seed", type=int, default=11, choices=range(10, 30), metavar="10..29",
                     help="原名单中的种子，默认 11")
    cli.add_argument("--view", choices=("overview", "board", "follow", "side"), default="overview",
                     help="全景、装配板、跟随夹爪或销尖侧视")
    cli.add_argument("--live", action="store_true",
                     help="重新运行一个 v6 闭环，关闭窗口即停止，不计分、不保存新实验")
    start = cli.add_mutually_exclusive_group()
    start.add_argument("--start", type=float, metavar="SECONDS", help="从指定仿真秒数回看")
    start.add_argument("--phase", metavar="PHASE", help="从第一次出现的阶段回看，如 ENTRY_SEARCH、N3、N4、INSERT")
    cli.add_argument("--speed", type=float, metavar="RATE", help="回看倍速，默认 1，范围 0.05 至 100")
    cli.add_argument("--paused", action="store_true", help="启动时暂停回看")
    cli.add_argument("--snapshot", type=Path, metavar="FILE.png",
                     help="离屏渲染当前回看帧并退出，需 RTX，不覆盖已有文件")
    args = cli.parse_args()
    if args.live and (args.start is not None or args.phase or args.speed is not None
                      or args.paused or args.snapshot):
        cli.error("--live 仅可搭配 --seed 和 --view，不能对新运行跳帧或变速。")
    if args.snapshot:
        p = args.snapshot = args.snapshot.expanduser().resolve()
        if p.suffix.lower() != ".png" or p.exists() or not p.parent.is_dir():
            cli.error("--snapshot 需要已有目录中的新 PNG 文件名。")
        if p.is_relative_to(PROJECT) or p.is_relative_to(ROOT / "FMB_v6_记录"):
            cli.error("请把截图保存在封存的工程和记录目录之外。")
    elif not os.environ.get("DISPLAY"):
        cli.error("当前没有图形桌面。请在本机 Ubuntu 桌面终端启动，或使用 --snapshot 输出 PNG。")
    if args.speed is None:
        args.speed = 1.0
    if not 0.05 <= args.speed <= 100:
        cli.error("--speed 需要在 0.05 到 100 之间。")
    if args.start is None:
        args.start = 0.0
    if not (PROJECT / "sim/scene.py").is_file():
        cli.error("请将 IsaacSim可视化 与 FMB_v6 放在同一父目录内。")
    return args


def launch(offscreen):
    kit = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab")) / "apps/isaaclab.python.kit"
    if not kit.is_file():
        raise SystemExit(f"未找到 {kit}，请将 ISAACLAB_PATH 指向 Isaac Lab 工作树。")
    # Do not let Kit consume the viewer flags. Import omni/pxr only after startup.
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    return SimulationApp(
        dict(
            headless=offscreen, hide_ui=False, disable_viewport_updates=False,
            renderer="RaytracedLighting", multi_gpu=False, limit_cpu_threads=6, fast_shutdown=True,
            window_width=1440, window_height=900, width=1280, height=720,
            extra_args=[
                "--/app/settings/persistent=false",
                "--/persistent/physics/visualizationSimulationOutput=false",
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/app/runLoops/main/rateLimitEnabled=true",
                "--/app/runLoops/main/rateLimitFrequency=60",
            ],
        ),
        experience=str(kit),
    )


def snapshot(app, viewport, dest):
    from omni.kit.viewport.utility import capture_viewport_to_file

    for _ in range(36):
        app.update()
    capture = capture_viewport_to_file(viewport, str(dest))
    task = asyncio.ensure_future(capture.wait_for_result())
    deadline = time.monotonic() + 45
    while app.is_running() and not task.done() and time.monotonic() < deadline:
        app.update()
    if not task.done():
        raise RuntimeError("等待 Isaac Sim 视口截图超时。")
    task.result()
    # Kit's future signals the GPU copy. The PNG writer completes later.
    while app.is_running() and time.monotonic() < deadline:
        app.update()
        if dest.is_file() and dest.stat().st_size >= 12:
            with dest.open("rb") as f:
                f.seek(-12, os.SEEK_END)
                if f.read() == b"\0\0\0\0IEND\xaeB`\x82":
                    print(f"[FMB] PNG  {dest}", flush=True)
                    return
    raise RuntimeError("Isaac Sim 未写出完整 PNG，请检查 RTX 和目录权限。")


def interrupt(*_):
    raise KeyboardInterrupt


def display(app, args, record, worker_env):
    import omni.timeline
    import omni.usd
    from controls import Panel
    from display_scene import Mirror
    from live_stream import Live

    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    mirror = Mirror(args.seed, record, args.view)
    if record is not None:
        i = record.initial(args)
        print(f"[FMB] REPLAY  seed {args.seed}  {record.stamp[i]:.3f}s  {record.phase[i]}  "
              f"{len(record.stamp)} frames", flush=True)
    with Live(args.seed, worker_env) if args.live else nullcontext() as live:
        panel = Panel(mirror, args, record, live)
        try:
            if args.snapshot:
                snapshot(app, mirror.viewport, args.snapshot)
                return
            # Finish initial USD upload before starting the playback clock.
            for _ in range(10):
                if not app.is_running():
                    return
                app.update()
            panel.wall = time.monotonic()
            while app.is_running() and not panel.quit:
                if omni.usd.get_context().get_stage() != mirror.stage:
                    break
                if timeline.is_playing():
                    timeline.stop()
                panel.update()
                app.update()
        finally:
            panel.close()


def main():
    args = parse()
    record = None
    if args.live:
        print(f"[FMB] LIVE  重新运行种子 {args.seed}。退出时停止并清理临时数据。", flush=True)
    else:
        from recording import Recording
        try:
            record = Recording(args.seed)
            record.initial(args)  # fail before launching Kit on a bad timestamp
        except (OSError, ValueError, KeyError) as err:
            raise SystemExit(str(err)) from err
    # Capture the shell environment before the GUI loads its own Kit plugins.
    worker_env = os.environ.copy()
    app = launch(args.snapshot is not None)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        display(app, args, record, worker_env)
    except KeyboardInterrupt:
        print("[FMB] 已停止。", flush=True)
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        return 1
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
